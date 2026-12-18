from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.config import Recipe
from app.coordinator import aggregate
from app.db.models import BOINCJob, ClientUpdate, Experiment, FLRound
from app.executors import Executor
from app.experiments import close_round, get, new_job, start
from app.protocol import INPUTS, atomic_write
from app.results import assimilate, expired, inputs
from app.storage import Artifacts

logger = logging.getLogger(__name__)


def fail_job(s: Session, workunit: str, message: str) -> None:
    job = s.scalars(select(BOINCJob).filter_by(boinc_workunit_name=workunit)).one()
    get(s, Experiment, get(s, FLRound, job.fl_round_id).experiment_id, lock=True)
    s.refresh(job)
    if job.status == "submitted":
        job.status = "failed"
        job.completed_at = datetime.now(UTC)
        job.error_message = message[:2000]


class Orchestrator:
    def __init__(self, db: sessionmaker[Session], store: Artifacts, executor: Executor):
        self.db = db
        self.store = store
        self.executor = executor

    def tick(self, eid: int) -> bool:
        """Claim one attempt, or advance a round. No DB locks during local training."""
        with self.db.begin() as s:
            exp = get(s, Experiment, eid, lock=True)
            if exp.status != "running":
                return False
            rnd = s.scalars(
                select(FLRound).filter_by(experiment_id=eid, round_number=exp.current_round)
            ).one()
            f = Recipe.model_validate(rnd.config_json).federated
            accepted = list(
                s.scalars(
                    select(ClientUpdate)
                    .filter_by(fl_round_id=rnd.id, accepted=True)
                    .order_by(ClientUpdate.logical_client_id)
                )
            )
            if len(accepted) >= rnd.min_success_clients:
                aggregate(s, self.store, exp, rnd, accepted)
                close_round(s, exp, rnd, "completed")
                future = Recipe.model_validate(exp.config_json).federated
                if rnd.round_number < future.rounds:
                    exp.status = "paused"
                    s.flush()
                    if f.auto_advance:
                        start(s, eid, rnd.round_number + 1)
                return True
            now = datetime.now(UTC)
            if expired(rnd.started_at, f.timeout, now):
                close_round(s, exp, rnd, "failed")
                return True
            done = {u.logical_client_id for u in accepted}
            latest = {
                job.logical_client_id: job
                for job in s.scalars(
                    select(BOINCJob).filter_by(fl_round_id=rnd.id).order_by(BOINCJob.attempt_id)
                )
            }
            pending = []
            available = len(done)
            for cid, job in sorted(latest.items()):
                if cid in done:
                    continue
                if job.status == "submitted" and expired(job.submitted_at, f.attempt_timeout, now):
                    job.status = "timeout"
                    job.completed_at = now
                    job.error_message = "Attempt timeout"
                if job.status in {"timeout", "failed"} and job.attempt_id < f.max_attempts:
                    job = new_job(rnd, cid, job.attempt_id + 1)
                    s.add(job)
                if job.status in {"pending", "submitted"}:
                    available += 1
                if job.status == "pending":
                    pending.append(job)
            if available < rnd.min_success_clients and not f.accept_late_results:
                close_round(s, exp, rnd, "failed")
                return True
            if not pending:
                return False
            job = min(pending, key=lambda j: (j.attempt_id, j.logical_client_id))
            task, cp, part = inputs(s, exp, rnd, job)
            job.status = "submitted"
            job.submitted_at = now
            name = job.boinc_workunit_name
            base_key, archive_key = cp.object_key, part.archive_object

        try:
            with TemporaryDirectory() as tmp:
                slot = Path(tmp)
                atomic_write(slot / INPUTS[0], task.model_dump_json().encode())
                self.store.fetch(base_key, slot / INPUTS[1], task.base_model_sha256)
                self.store.fetch(archive_key, slot / INPUTS[2], task.partition_sha256)
                result_name = self.executor.submit(name, task, slot)
                if result_name is not None:
                    with self.db.begin() as s:
                        assimilate(s, self.store, name, result_name, slot)
        except Exception as exc:
            logger.exception("Failed attempt %s", name)
            with self.db.begin() as s:
                fail_job(s, name, str(exc))
        return True

    def cycle(self) -> bool:
        with self.db() as s:
            ids = list(s.scalars(select(Experiment.id).filter_by(status="running")))
        progressed = False
        for eid in ids:
            try:
                progressed |= self.tick(eid)
            except Exception:
                logger.exception("Could not advance experiment %s", eid)
        return progressed
