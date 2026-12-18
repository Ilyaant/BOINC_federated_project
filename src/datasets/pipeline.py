"""Split whole images centrally, then preprocess a single partition locally."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from .archives import (
    MANIFEST,
    MAX_MANIFEST,
    ClientManifest,
    ImageRecord,
    open_image,
    read_archive,
    staged_files,
)
from .partition import FederatedPartitioner, Sample
from .preprocessing import (
    SPLIT_NAMES,
    VALID_EXTENSIONS,
    LabeledPath,
    groups_leak_across_splits,
    preprocess_image,
    split_labeled_by_group,
)


def _split_images(
    names: set[str], options: dict, seed: int
) -> tuple[dict[str, list[LabeledPath]], dict[Path, Path]]:
    files = (Path(name) for name in names if not name.endswith("/"))
    paths = sorted(
        p
        for p in files
        if p.suffix.lower() in VALID_EXTENSIONS
        and not any(part.startswith(".") or part == "__MACOSX" for part in p.parts)
    )
    if not paths or any(len(p.parts) < 2 for p in paths):
        raise ValueError("Expected images inside class directories")

    # Accept both the contents of a dataset directory and a ZIP wrapping it.
    depth = 0
    while paths[0].parts[depth] not in SPLIT_NAMES and all(
        len(p.parts) > depth + 2 and p.parts[depth] == paths[0].parts[depth] for p in paths
    ):
        depth += 1
    presplit = any(p.parts[depth] in SPLIT_NAMES for p in paths)
    keep = presplit and options["preserve_splits"]
    assigned: dict[str, list[LabeledPath]] = {split: [] for split in SPLIT_NAMES}
    labeled = []
    relative = {}
    for path in paths:
        parts = path.parts[depth:]
        if presplit:
            if parts[0] not in SPLIT_NAMES or len(parts) < 3:
                raise ValueError("Mixed or malformed split/class layout")
            split, cls, *rest = parts
            if keep:
                assigned[split].append((path, cls))
            else:
                # A re-split can bring identically named files together.
                rest.insert(0, split)
        else:
            cls, *rest = parts
        relative[path] = Path(*rest)
        labeled.append((path, cls))

    if keep:
        if options["group_by"] == "sample" and groups_leak_across_splits(assigned):
            raise ValueError("Sample leakage across splits; use preserve_splits=false to re-split")
    else:
        train, val = options["train_ratio"], options["val_ratio"]
        assigned, _ = split_labeled_by_group(
            labeled, train, val, 1 - (train + val), seed, options["group_by"]
        )
    return assigned, relative


def _distribute(samples: list[Sample], split: str, fed: dict, seed: int) -> dict[int, list[Sample]]:
    size = fed["num_clients"]
    if split == "train" and len(samples) < size:
        raise ValueError("Need at least one train image per client")
    partitioner = FederatedPartitioner(samples, size, seed)
    match fed["partition"]:
        case "iid":
            return partitioner.iid()
        case "stratified":
            return partitioner.stratified()
        case "dirichlet":
            minimum = fed["dirichlet_min_size"]
            if split != "train":
                # Validation and test can legitimately be smaller than the client pool.
                minimum = min(minimum, len(samples) // size)
            return partitioner.dirichlet(alpha=fed["dirichlet_alpha"], min_size=minimum)
        case _:
            raise ValueError("Unknown partition strategy")


def _write_client(
    source: ZipFile,
    target: Path,
    client_id: int,
    classes: list[str],
    parts: dict[str, dict[int, list[Sample]]],
    relative: dict[Path, Path],
    stats: dict,
) -> dict:
    images = []
    # ZipInfo sets a fixed timestamp, ZIP_STORED preserves source image bytes.
    with ZipFile(target, "x") as output:
        for split in SPLIT_NAMES:
            for name, label in parts[split][client_id]:
                data = source.read(name)
                with open_image(data) as image:
                    image.verify()
                path = f"{split}/{classes[label]}/{relative[Path(name)]}"
                output.writestr(ZipInfo(path), data)
                images.append(
                    ImageRecord(
                        path=path, split=split, label=label, sha256=sha256(data).hexdigest()
                    )
                )
        manifest = ClientManifest(client_id=client_id, classes=classes, images=images, **stats)
        payload = manifest.model_dump_json().encode("utf-8")
        if len(payload) > MAX_MANIFEST:
            raise ValueError("Manifest exceeds size limit")
        output.writestr(ZipInfo(MANIFEST), payload)
    return manifest.model_dump()


def partition(source: Path, dest: Path, cfg: dict) -> dict:
    """Create deterministic, individually atomic client ZIPs; return train statistics."""
    fed, seed = cfg["federated"], cfg["seed"]
    with read_archive(source) as (archive, names), staged_files(dest) as staging:
        assigned, relative = _split_images(names, cfg["preprocessing"], seed)
        classes = sorted({cls for items in assigned.values() for _, cls in items})
        labels = {cls: i for i, cls in enumerate(classes)}
        parts = {}
        for split, items in assigned.items():
            # Same class/path order as load_split(), with global instead of local labels.
            samples = [(str(p), labels[c]) for p, c in sorted(items, key=lambda t: (t[1], t[0]))]
            parts[split] = _distribute(samples, split, fed, seed)
        counts = Counter(labels[c] for _, c in assigned["train"])
        stats = FederatedPartitioner.statistics(parts["train"])
        clients = []
        for client_id in range(fed["num_clients"]):
            path = staging / f"{client_id}.zip"
            if source.absolute() == (dest / path.name).absolute():
                raise ValueError("Client archive would overwrite source dataset")
            clients.append(
                _write_client(archive, path, client_id, classes, parts, relative, stats[client_id])
            )
    return {"classes": classes, "class_counts": dict(counts), "clients": clients}


def prepare(
    archive: Path,
    dest: Path,
    cfg: dict,
    client_id: int,
    classes: list[str],
    splits: tuple[str, ...] = SPLIT_NAMES,
) -> dict[str, list[tuple[Path, int]]]:
    """Validate the whole index but read and process only requested splits."""
    options = cfg["preprocessing"]
    if not set(splits) <= set(SPLIT_NAMES):
        raise ValueError("Unknown split")
    result = {split: [] for split in splits}
    with read_archive(archive) as (source, names), staged_files(dest) as staging:
        if MANIFEST not in names or source.getinfo(MANIFEST).file_size > MAX_MANIFEST:
            raise ValueError("Missing or oversized manifest")
        manifest = ClientManifest.model_validate_json(source.read(MANIFEST))
        manifest.check(names, client_id, classes)
        for idx, item in enumerate(manifest.images):
            if item.split not in result:
                continue
            data = source.read(item.path)
            if sha256(data).hexdigest() != item.sha256:
                raise ValueError(f"SHA256 mismatch: {item.path}")
            # Only internally generated names reach the filesystem. Client prefix
            # allows several partitions to share a central evaluation directory.
            suffix = Path(item.path).suffix.lower() if options["prepared"] else ".png"
            path = staging / f"{client_id}-{item.split}-{idx}{suffix}"
            with open_image(data) as image:
                if options["prepared"]:
                    image.verify()
                    path.write_bytes(data)
                else:
                    corrected = preprocess_image(
                        image,
                        options["sigma"],
                        options["contrast_gain"],
                        options["preserve_mean"],
                        options["cutoff_percent"],
                        options["downscale"],
                    )
                    corrected.save(path, format="PNG", compress_level=1)
            result[item.split].append((dest / path.name, item.label))
    return result
