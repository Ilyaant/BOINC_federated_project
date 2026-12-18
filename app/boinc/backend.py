from __future__ import annotations

import logging
import re
import shutil
import subprocess
from abc import ABC, abstractmethod
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory

from app.config import Boinc
from app.protocol import INPUTS, Task, atomic_write, encode

logger = logging.getLogger(__name__)


class BoincBackend(ABC):
    @abstractmethod
    def submit(self, name: str, task: Task, slot: Path) -> None:
        """Submit a validated slot; transport-specific result delivery is asynchronous."""


class CreateWork(BoincBackend):
    def __init__(self, cfg: Boinc, dry_run: bool = False):
        self.cfg = cfg
        self.dry_run = dry_run
        if cfg.wrapper_version != "25":
            raise ValueError("Install matching version.xml and wrapper release 25")
        if not re.fullmatch(r"\d+\.\d{2}", cfg.app_version):
            raise ValueError("Use major.minor with two decimal digits, e.g. 1.00")

    def commands(self, name: str, task: Task, slot: Path) -> list[list[str]]:
        if not re.fullmatch(r"fl_\d+_\d+_\d+_\d+", name):
            raise ValueError("Invalid workunit name")
        cfg = self.cfg
        physical = [f"{name}_{logical}" for logical in INPUTS]
        stage = [["bin/stage_file", "--copy", str(slot / filename)] for filename in physical]
        return [
            *stage,
            [
                cfg.create_work_path,
                "--appname",
                cfg.app_name,
                "--app_version_num",
                str(int(Decimal(cfg.app_version) * 100)),
                "--wu_name",
                name,
                "--wu_template",
                cfg.input_template,
                "--result_template",
                cfg.output_template,
                "--command_line",
                "--config job.toml",
                "--delay_bound",
                str(task.config.federated.attempt_timeout),
                *physical,
            ],
        ]

    def submit(self, name: str, task: Task, slot: Path) -> None:
        task.validate_inputs(slot)
        if Task.model_validate_json((slot / INPUTS[0]).read_bytes()) != task:
            raise ValueError("Unexpected task metadata")
        cfg = self.cfg
        commands = self.commands(name, task, slot.resolve())
        if self.dry_run:
            root = cfg.results_dir.resolve() / "dry-run"
            root.mkdir(parents=True, exist_ok=True)
            final = root / name
            if final.exists():
                task.validate_inputs(final)
                if (final / INPUTS[0]).read_bytes() != (slot / INPUTS[0]).read_bytes():
                    raise ValueError("Conflicting dry-run task")
                return
            with TemporaryDirectory(dir=root) as tmp:
                staging = Path(tmp)
                for filename in INPUTS:
                    shutil.copyfile(slot / filename, staging / filename)
                    (staging / f"{name}_{filename}").hardlink_to(staging / filename)
                atomic_write(staging / "argv.json", encode(self.commands(name, task, final)))
                staging.rename(final)
            return
        for filename in INPUTS:
            (slot / f"{name}_{filename}").hardlink_to(slot / filename)
        for args in commands:
            logger.info("BOINC command=%s workunit=%s", args[0], name)
            try:
                proc = subprocess.run(
                    args,
                    cwd=cfg.project_dir,
                    text=True,
                    capture_output=True,
                    timeout=cfg.command_timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                if args[0] != cfg.create_work_path:
                    raise
                # The server may have committed the workunit before the CLI timed out.
                # Keep this attempt eligible for the callback until its normal deadline.
                logger.warning("create_work timed out for %s; awaiting BOINC callback", name)
                return
            if proc.returncode:
                raise RuntimeError(f"{args[0]} exited {proc.returncode}: {proc.stderr[-1000:]}")
