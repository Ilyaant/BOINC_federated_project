"""ZIP boundaries shared by dataset ingestion and local preprocessing."""

import stat
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from zipfile import BadZipFile, ZipFile
from zlib import error as ZlibError

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from .preprocessing import VALID_EXTENSIONS

MANIFEST = "manifest.json"
MAX_MEMBER = 512 * 1024**2
MAX_MANIFEST = 64 * 1024**2
MAX_TOTAL = 64 * 1024**3
MAX_ENTRIES = 100_000


class ImageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    path: str
    split: Literal["train", "val", "test"]
    label: int = Field(ge=0)
    sha256: str = Field(pattern="^[0-9a-f]{64}$")


class ClientManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_id: StrictInt
    classes: list[str]
    num_images: StrictInt = Field(gt=0)
    class_distribution: dict[int, StrictInt]
    images: list[ImageRecord]

    def check(self, names: set[str], client_id: int, classes: list[str]) -> None:
        if self.client_id != client_id or self.classes != classes:
            raise ValueError("Manifest client_id or classes do not match the task")
        if not classes or classes != sorted(set(classes)):
            raise ValueError("Expected a sorted, unique global class list")

        train = Counter()
        expected = {MANIFEST}
        for item in self.images:
            path = Path(item.path)
            if (
                item.path in expected
                or item.label >= len(classes)
                or len(path.parts) < 3
                or path.parts[:2] != (item.split, classes[item.label])
                or path.suffix.lower() not in VALID_EXTENSIONS
            ):
                raise ValueError(f"Invalid image path or label: {item.path}")
            expected.add(item.path)
            if item.split == "train":
                train[item.label] += 1
        if names != expected:
            raise ValueError("ZIP contents differ from manifest")
        if train.total() != self.num_images or dict(train) != self.class_distribution:
            raise ValueError("Manifest training counts are inconsistent")


@contextmanager
def read_archive(path: Path) -> Iterator[tuple[ZipFile, set[str]]]:
    """Check every entry, even ignored metadata. Never extract paths supplied by ZIP."""
    try:
        with ZipFile(path) as archive:
            if len(archive.infolist()) > MAX_ENTRIES:
                raise ValueError("Too many ZIP entries")
            total = 0
            names = set()
            for info in archive.infolist():
                name = info.filename
                kind = stat.S_IFMT(info.external_attr >> 16)
                if (
                    name != info.orig_filename
                    or "\\" in name
                    or ":" in name
                    or any(p in {"", ".", ".."} for p in name.removesuffix("/").split("/"))
                    or kind not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG)
                    or info.flag_bits & 1
                    or name in names
                ):
                    raise ValueError(f"Unsafe or duplicate ZIP entry: {name!r}")
                names.add(name)
                total += info.file_size
                if total > MAX_TOTAL or info.file_size > MAX_MEMBER:
                    raise ValueError("ZIP exceeds unpacked size limit")
            yield archive, names
    except (BadZipFile, ZlibError, NotImplementedError) as exc:
        raise ValueError("Invalid ZIP or CRC") from exc


@contextmanager
def staged_files(dest: Path) -> Iterator[Path]:
    """Only publish completed files, replacing (rather than following) existing links."""
    if dest.is_symlink():
        raise ValueError("Unsafe destination directory")
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as staging:
        root = Path(staging)
        yield root
        for path in root.iterdir():
            path.replace(dest / path.name)


def open_image(data: bytes) -> Image.Image:
    """Restrict Pillow to supported raster decoders, including for prepared data."""
    try:
        image = Image.open(BytesIO(data), formats=("PNG", "JPEG", "TIFF", "BMP"))
        if Image.MAX_IMAGE_PIXELS and image.width * image.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("Image exceeds pixel limit")
        return image
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or oversized image") from exc
