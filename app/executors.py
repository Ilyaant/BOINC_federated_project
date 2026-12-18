from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Protocol

from app.protocol import Task


class Executor(Protocol):
    def submit(self, name: str, task: Task, slot: Path) -> str | None:
        """Return the result name for synchronous execution; None for queued work."""
        ...


class LocalExecutor:
    def submit(self, name: str, task: Task, slot: Path) -> str:
        env = {
            k: os.environ[k]
            for k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
            if k in os.environ
        }
        env.update(
            HOME=str(slot),
            TMPDIR=str(slot),
            HF_HUB_OFFLINE="1",
            OMP_NUM_THREADS=str(task.config.worker.threads),
        )
        process = subprocess.run(
            [sys.executable, "-m", "worker", "--task", str(slot / "task.json")],
            timeout=task.config.federated.attempt_timeout,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if process.returncode:
            raise RuntimeError(f"Worker exit {process.returncode}: {process.stderr[-1500:]}")
        return f"{name}_local"
