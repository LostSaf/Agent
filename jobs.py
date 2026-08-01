"""Background job registry.

A build is four generations plus four multi-image critiques -- minutes,
not seconds. A parent agent cannot sit inside a blocking tool call that
long: it stalls the conversation and any timeout on the parent's side
kills work that already cost real money.

So the tool surface is start / poll / collect. The parent fires a build,
keeps talking, and checks back. Jobs run on threads because Playwright's
sync API is thread-safe but cannot be driven from inside an asyncio
event loop -- if your parent agent is async, keep this boundary.
"""

from __future__ import annotations

import json
import pathlib
import threading
import time
import traceback
import uuid
from dataclasses import asdict, dataclass, field
from typing import Literal

State = Literal["queued", "running", "done", "failed"]


@dataclass
class Job:
    id: str
    brief: str
    state: State = "queued"
    round: int = 0
    max_rounds: int = 4
    scores: list[int] = field(default_factory=list)
    best_score: int = 0
    outdir: str = ""
    reads_as: str = ""
    issues: list[str] = field(default_factory=list)
    error: str = ""
    started: float = 0.0
    finished: float = 0.0

    @property
    def elapsed(self) -> float:
        end = self.finished or time.time()
        return round(end - self.started, 1) if self.started else 0.0


class JobStore:
    """In-memory registry with a disk mirror.

    The mirror exists so a parent agent that restarts mid-build can still
    collect the result -- the expensive part already happened on disk.
    """

    def __init__(self, root: str | pathlib.Path = "runs"):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def create(self, brief: str, max_rounds: int) -> Job:
        jid = uuid.uuid4().hex[:8]
        job = Job(
            id=jid,
            brief=brief,
            max_rounds=max_rounds,
            outdir=str(self.root / jid),
        )
        with self._lock:
            self._jobs[jid] = job
        self._flush(job)
        return job

    def get(self, jid: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(jid)
        if job:
            return job
        # Fall back to the disk mirror.
        path = self.root / jid / "job.json"
        if path.exists():
            job = Job(**json.loads(path.read_text(encoding="utf-8")))
            with self._lock:
                self._jobs[jid] = job
            return job
        return None

    def update(self, job: Job, **fields) -> Job:
        with self._lock:
            for key, value in fields.items():
                setattr(job, key, value)
        self._flush(job)
        return job

    def list(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.started, reverse=True)

    def _flush(self, job: Job) -> None:
        d = pathlib.Path(job.outdir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(asdict(job), indent=2), encoding="utf-8")


def run_job(store: JobStore, job: Job, agent_factory, times: list[float] | None = None) -> None:
    """Execute a build, mirroring progress into the store as it goes."""
    store.update(job, state="running", started=time.time())
    try:
        agent = agent_factory()

        def on_round(index: int, score: int, critique: dict) -> None:
            store.update(
                job,
                round=index + 1,
                scores=job.scores + [score],
                best_score=max(job.best_score, score),
                reads_as=critique.get("reads_as", ""),
                issues=critique.get("issues", [])[:4],
            )

        agent.on_round = on_round
        best = agent.build(
            job.brief,
            max_rounds=job.max_rounds,
            outdir=job.outdir,
            times=times,
        )
        store.update(
            job,
            state="done",
            best_score=best.score,
            reads_as=best.critique.get("reads_as", ""),
            issues=best.critique.get("issues", [])[:4],
            finished=time.time(),
        )
    except Exception:
        store.update(
            job,
            state="failed",
            error=traceback.format_exc(limit=4),
            finished=time.time(),
        )


def spawn(store: JobStore, job: Job, agent_factory, times: list[float] | None = None) -> None:
    threading.Thread(
        target=run_job, args=(store, job, agent_factory, times), daemon=True
    ).start()
