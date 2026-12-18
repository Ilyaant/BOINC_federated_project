from __future__ import annotations

import argparse
import logging
import os
import signal
from threading import Event

import torch
from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.boinc.assimilator import ResultAssimilator
from app.boinc.backend import CreateWork
from app.config import load
from app.executors import LocalExecutor
from app.experiments import sessions
from app.orchestrator import Orchestrator
from app.protocol import configure_logging
from app.storage import Artifacts

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["init", "run", "once"])
    args = parser.parse_args()
    settings = load()
    configure_logging(settings.logging.level)
    torch.set_num_threads(settings.recipe.worker.threads)
    store = Artifacts(settings.storage)
    db = sessions(settings)
    if args.action == "init":
        os.environ.setdefault("DATABASE_URL", f"sqlite:///{settings.database.local_path}")
        command.upgrade(Config("alembic.ini"), "head")
        store.initialize()
        return

    backend = settings.executor
    executor = (
        LocalExecutor()
        if backend == "local"
        else CreateWork(settings.boinc, dry_run=backend == "dry-run")
    )
    runner = Orchestrator(db, store, executor)
    incoming = ResultAssimilator(db, store, settings.boinc.results_dir)
    shutdown = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: shutdown.set())

    # One consumer owns a BOINC spool. Transaction locks still protect API mutations.
    with db.kw["bind"].connect() as lease:
        if lease.dialect.name == "postgresql":
            if not lease.scalar(text("SELECT pg_try_advisory_lock(71583021)")):
                raise RuntimeError("Another orchestrator is active")
            lease.commit()
        logger.info("Orchestrator started: executor=%s", backend)
        while not shutdown.is_set():
            if lease.dialect.name == "postgresql":
                lease.execute(text("SELECT 1"))
                lease.commit()
            if backend != "local":
                incoming.drain()
            changed = runner.cycle()
            if args.action == "once":
                break
            if not changed:
                shutdown.wait(2)


if __name__ == "__main__":
    main()
