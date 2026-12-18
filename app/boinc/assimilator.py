import json
import logging
import shutil
from pathlib import Path
from uuid import uuid4

from sqlalchemy.exc import NoResultFound
from sqlalchemy.orm import Session, sessionmaker

from app.orchestrator import fail_job
from app.protocol import OUTPUTS, verify
from app.results import assimilate
from app.storage import Artifacts

logger = logging.getLogger(__name__)


class ResultAssimilator:
    def __init__(self, db: sessionmaker[Session], store: Artifacts, root: Path):
        self.db = db
        self.store = store
        self.root = root

    def drain(self) -> None:
        """Only consume atomically published deliveries. Resume interrupted claims."""
        self.root.mkdir(parents=True, exist_ok=True)
        for ready in self.root.glob("*.ready"):
            claimed = ready.with_suffix(".processing")
            if not claimed.exists():
                ready.rename(claimed)
        for slot in sorted(self.root.glob("*.processing")):
            try:
                meta = json.loads((slot / "delivery.json").read_bytes())
                name = meta["workunit"]
                if slot.stem != f"{name}_{meta['result']}":
                    raise ValueError("Unexpected delivery identity")
                with self.db.begin() as s:
                    if meta["error"] is not None:
                        fail_job(s, name, f"BOINC error mask {meta['error']}")
                    else:
                        for filename in OUTPUTS:
                            verify(slot / filename, meta["sha256"][filename])
                        assimilate(s, self.store, name, meta["result"], slot)
                done = slot.with_suffix(".done")
                slot.rename(done)
                shutil.rmtree(done)
            except (ValueError, KeyError, FileNotFoundError):
                logger.exception("Invalid BOINC delivery %s", slot)
                # Keep invalid files for diagnosis. Never expose a partial result to FedAvg.
                try:
                    with self.db.begin() as s:
                        name = "_".join(slot.name.split("_")[:5])
                        fail_job(s, name, "Invalid BOINC delivery")
                except NoResultFound:
                    logger.warning("Ignoring unknown workunit %s", name)
                slot.rename(slot.with_suffix(f".{uuid4().hex}.rejected"))
            except Exception:
                logger.exception("Transient assimilation error %s; will retry", slot)
