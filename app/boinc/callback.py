#!/usr/bin/env python3
"""Standalone BOINC script_assimilator hook. Needs no DB or S3 credentials."""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def publish(root: Path, args: list[str]) -> None:
    error = None
    files = {}
    if args[0] == "--error":
        _, error, name, wu_id, _batch = args
        result = f"failed_{int(wu_id)}"
    else:
        name, result_id, *pairs = args
        result = f"result_{int(result_id)}"
        if len(pairs) != 4:
            raise ValueError("Expected two files2 pairs")
        files = dict(zip(pairs[1::2], pairs[::2], strict=True))
        if set(files) != {"result.json", "update.safetensors"}:
            raise ValueError("Unexpected output files")
    if not re.fullmatch(r"fl_\d+_\d+_\d+_\d+", name):
        raise ValueError("Invalid workunit")
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{name}_{result}.ready"
    if target.exists():
        return
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        checksums = {}
        for logical, physical in files.items():
            dest = stage / logical
            shutil.copyfile(physical, dest)
            with dest.open("rb") as stream:
                checksums[logical] = hashlib.file_digest(stream, "sha256").hexdigest()
        (stage / "delivery.json").write_text(
            json.dumps(
                {
                    "workunit": name,
                    "result": result,
                    "error": error,
                    "sha256": checksums,
                }
            )
        )
        stage.rename(target)


if __name__ == "__main__":
    publish(Path(os.environ["BOINC_RESULTS_DIR"]), sys.argv[1:])
