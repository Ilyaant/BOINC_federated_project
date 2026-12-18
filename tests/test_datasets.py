import json
import stat
from collections import Counter
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import numpy as np
import pytest
import torch
from PIL import Image

from src.datasets import PatchExtractor, TexturePatchDataset
from src.datasets.pipeline import partition, prepare
from src.datasets.preprocessing import (
    flatfield_correct_grayscale,
    groups_leak_across_splits,
    sample_group_id,
    split_labeled_by_group,
)


@pytest.fixture
def cfg() -> dict:
    return {
        "seed": 42,
        "federated": {
            "num_clients": 2,
            "partition": "stratified",
            "dirichlet_alpha": 0.5,
            "dirichlet_min_size": 1,
        },
        "preprocessing": {
            "prepared": False,
            "preserve_splits": False,
            "group_by": "none",
            "train_ratio": 0.7,
            "val_ratio": 0.15,
            "sigma": 4.0,
            "contrast_gain": 2.0,
            "preserve_mean": True,
            "cutoff_percent": 0.0,
            "downscale": 2,
        },
    }


def png(seed: int = 0) -> bytes:
    data = np.random.default_rng(seed).integers(0, 256, (24, 32, 3), dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(data).save(buffer, "PNG")
    return buffer.getvalue()


def pack(path: Path, files: dict[str, bytes]) -> Path:
    with ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


@pytest.mark.parametrize("strategy", ["iid", "stratified", "dirichlet"])
def test_partition_reproducible_raw_images(tmp_path, cfg, strategy):
    cfg["federated"]["partition"] = strategy
    files = {f"{c}/sub/{i}.png": png(i) for c in ("В", "A") for i in range(10)}
    source = pack(tmp_path / "input.zip", files)
    first = partition(source, tmp_path / "a", cfg)
    pack(source, dict(reversed(files.items())))
    assert partition(source, tmp_path / "b", cfg) == first
    assert set(first) == {"classes", "class_counts", "clients"}
    assert first["classes"] == ["A", "В"]
    assert first["class_counts"] == {0: 7, 1: 7}
    seen = []
    for cid, client in enumerate(first["clients"]):
        assert client["client_id"] == cid
        path = tmp_path / "a" / f"{cid}.zip"
        assert (
            sha256(path.read_bytes()).digest()
            == sha256((tmp_path / "b" / path.name).read_bytes()).digest()
        )
        with ZipFile(path) as archive:
            assert json.loads(archive.read("manifest.json")) == json.loads(json.dumps(client))
            train = Counter()
            for record in client["images"]:
                split, name = record["path"].split("/", 1)
                assert archive.read(record["path"]) == files[name]
                assert first["classes"][record["label"]] == name.split("/")[0]
                seen.append(name)
                if split == "train":
                    train[record["label"]] += 1
            assert client["class_distribution"] == dict(train)
            assert client["num_images"] == train.total() > 0
    assert sorted(seen) == sorted(files)


@pytest.mark.parametrize("prefix", ["capture{}", "15_11_17(2-{})пп(20)"])
def test_group_by_sample_with_and_without_subseries(prefix):
    frames = [
        (Path(f"{prefix.format(i)}-1-{frame}.jpg"), "G") for i in range(7) for frame in range(3)
    ]
    split, manifest = split_labeled_by_group(frames, group_by="sample")
    assert not groups_leak_across_splits(split)
    assert all(split.values())
    assert sorted(item for items in split.values() for item in items) == sorted(frames)
    assert sum(item["groups"] for item in manifest["counts"].values()) == 7


def test_presplit_global_labels_partial_prepare_and_leak_check(tmp_path, cfg):
    cfg["preprocessing"].update(prepared=True, preserve_splits=True)
    files = {
        "wrapped/train/A/x-1-1.png": png(0),
        "wrapped/train/B/y-1-1.png": png(1),
        "wrapped/test/A/x-2-1.png": png(2),
        "wrapped/val/B/z-1-1.png": png(3),
        "wrapped/split_manifest.json": b"{}",
    }
    source = pack(tmp_path / "input.zip", files)
    manifest = partition(source, tmp_path, cfg)
    assert manifest["class_counts"] == {0: 1, 1: 1}
    dest = tmp_path / "eval"
    for cid in range(2):
        result = prepare(tmp_path / f"{cid}.zip", dest, cfg, cid, ["A", "B"], ("val", "test"))
        assert set(result) == {"val", "test"}
        if cid == 0:
            assert [(p.read_bytes(), label) for p, label in result["val"]] == [(png(3), 1)]
            assert [(p.read_bytes(), label) for p, label in result["test"]] == [(png(2), 0)]
        else:
            assert result == {"val": [], "test": []}
    assert len(list(dest.iterdir())) == 2
    cfg["preprocessing"]["group_by"] = "sample"
    with pytest.raises(ValueError, match="leakage"):
        partition(source, tmp_path, cfg)
    cfg["preprocessing"]["preserve_splits"] = False
    regrouped = partition(source, tmp_path, cfg)
    splits = {}
    for client in regrouped["clients"]:
        for record in client["images"]:
            group = sample_group_id(record["path"])
            assert splits.setdefault(group, record["split"]) == record["split"]
    assert set(splits) == {"x", "y", "z"}


def test_local_preprocessing_and_tiny_flatfield(tmp_path, cfg):
    source = pack(tmp_path / "input.zip", {"A/x.png": png(0), "B/y.png": png(1)})
    manifest = partition(source, tmp_path, cfg)
    result = prepare(tmp_path / "0.zip", tmp_path / "local", cfg, 0, manifest["classes"])
    assert result["val"] == result["test"] == []
    [(path, label)] = result["train"]
    with Image.open(BytesIO(png(label))) as raw, Image.open(path) as out:
        expected = flatfield_correct_grayscale(raw, sigma=4.0, contrast_gain=2, downscale=2)
        assert out.mode == "L" and out.size == raw.size
        assert out.tobytes() == expected.tobytes()
        assert out.tobytes() != raw.convert("L").tobytes()
    assert flatfield_correct_grayscale(Image.new("L", (3, 4), 50)).getextrema() == (50, 50)


def test_patch_grid_padding_and_lazy_dataset(tmp_path):
    image = Image.fromarray(np.arange(23 * 17, dtype=np.uint8).reshape(17, 23))
    path = tmp_path / "image.png"
    image.save(path)
    extractor = PatchExtractor(patch_size=8, overlap=0.5, normalize=False)
    assert extractor.coordinates(path) == [(x, y) for y in [0, 4, 8, 9] for x in [0, 4, 8, 12, 15]]
    tensor = extractor.load_image(path)
    assert torch.equal(extractor.extract_patch(image, 15, 9), tensor[:, 9:, 15:])
    assert extractor.extract_patch(Image.new("L", (2, 3)), 0, 0).shape == (1, 8, 8)
    ds = TexturePatchDataset([(path, 2)], patch_size=8, downscale=2, epoch_fraction=0.5)
    assert ds.num_images == 1 and ds.num_patches == 2 and len(ds) == 1
    assert not ds._image_cache
    assert ds[0]["label"] == 2 and len(ds._image_cache) == 1


@pytest.mark.parametrize("name", ["../out", "/abs.png", "C:/file", "a\\b", "a/../file", "symlink"])
def test_unsafe_zip_entries_rejected_even_for_metadata(tmp_path, cfg, name):
    source = pack(tmp_path / "input.zip", {"A/x.png": png(), "B/y.png": png()})
    entry = ZipInfo(name)
    if name == "symlink":
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
    with ZipFile(source, "a") as archive:
        archive.writestr(entry, "outside")
    with pytest.raises(ValueError, match="Unsafe"):
        partition(source, tmp_path / "clients", cfg)
    with pytest.raises(ValueError, match="Unsafe"):
        prepare(source, tmp_path / "local", cfg, 0, ["A", "B"])
    assert not (tmp_path / "local").exists()


def test_failed_partition_keeps_previous_archives(tmp_path, cfg):
    source = pack(tmp_path / "input.zip", {"A/x.png": png(), "B/y.png": b"broken"})
    existing = tmp_path / "0.zip"
    existing.write_bytes(b"previous")
    with pytest.raises(ValueError, match="image"):
        partition(source, tmp_path, cfg)
    assert existing.read_bytes() == b"previous"
    assert not (tmp_path / "1.zip").exists()


@pytest.mark.parametrize("strategy", ["stratified", "dirichlet"])
def test_small_training_sets_without_empty_clients(tmp_path, cfg, strategy):
    cfg["federated"].update(num_clients=3, partition=strategy)
    cfg["preprocessing"]["preserve_splits"] = True
    source = pack(
        tmp_path / "input.zip",
        {
            "train/A/a.png": png(),
            "train/A/b.png": png(),
            "train/B/c.png": png(),
            "val/B/d.png": png(),
        },
    )
    meta = partition(source, tmp_path, cfg)
    assert [c["num_images"] for c in meta["clients"]] == [1, 1, 1]
    assert sum(len(c["images"]) for c in meta["clients"]) == 4
    cfg["federated"]["num_clients"] = 4
    with pytest.raises(ValueError, match="train image"):
        partition(source, tmp_path, cfg)


@pytest.mark.parametrize(
    "change", ["sha", "client", "classes", "label", "counts", "extra", "missing"]
)
def test_manifest_integrity(tmp_path, cfg, change):
    source = pack(tmp_path / "input.zip", {"A/x.png": png(), "B/y.png": png()})
    meta = partition(source, tmp_path, cfg)["clients"][0]
    name = meta["images"][0]["path"]
    files = {name: png()}
    match change:
        case "sha":
            files[name] = png(7)
        case "client":
            meta["client_id"] = 1
        case "classes":
            meta["classes"].reverse()
        case "label":
            meta["images"][0]["label"] = 1
        case "counts":
            meta["num_images"] += 1
        case "extra":
            files["extra.png"] = png()
        case "missing":
            files.clear()
    files["manifest.json"] = json.dumps(meta).encode()
    bad = pack(tmp_path / "bad.zip", files)
    with pytest.raises(ValueError):
        prepare(bad, tmp_path / "local", cfg, 0, ["A", "B"])
    assert not list((tmp_path / "local").iterdir())
