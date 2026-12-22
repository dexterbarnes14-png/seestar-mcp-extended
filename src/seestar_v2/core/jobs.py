"""Async background job runner with progress, cancel, and structured results."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class JobRecord:
    job_id: str
    name: str
    status: str = "running"  # running | done | failed | cancelled
    progress: float = 0.0
    message: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    result: Any = None
    error: str | None = None
    task: asyncio.Task[Any] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "status": self.status,
            "progress": round(self.progress, 3),
            "message": self.message,
            "elapsed_s": round((self.finished_at or time.time()) - self.started_at, 2),
            "result": self.result,
            "error": self.error,
        }


class JobManager:
    """Tracks concurrent background tasks cleanly with bounded completed-job history."""

    def __init__(self, max_history: int = 200) -> None:
        self._jobs: dict[str, JobRecord] = {}
        self._max_history = max(10, int(max_history))

    def _prune(self) -> None:
        if len(self._jobs) <= self._max_history:
            return
        finished = sorted(
            (r for r in self._jobs.values() if r.status != "running"),
            key=lambda r: r.finished_at or r.started_at,
        )
        excess = len(self._jobs) - self._max_history
        for rec in finished[:excess]:
            self._jobs.pop(rec.job_id, None)

    def start(self, name: str, coro_fn: Callable[[], Awaitable[Any]]) -> dict[str, Any]:
        self._prune()
        jid = uuid.uuid4().hex[:10]
        rec = JobRecord(job_id=jid, name=name)
        self._jobs[jid] = rec

        async def _runner() -> None:
            try:
                rec.result = await coro_fn()
                rec.status = "done"
                rec.progress = 1.0
            except asyncio.CancelledError:
                rec.status = "cancelled"
            except Exception as exc:
                rec.status = "failed"
                rec.error = str(exc)
            finally:
                rec.finished_at = time.time()

        rec.task = asyncio.create_task(_runner())
        return {"ok": True, "job_id": jid, "name": name, "status": "running"}

    def get(self, job_id: str) -> dict[str, Any] | None:
        rec = self._jobs.get(job_id)
        return rec.to_dict() if rec else None

    def list_all(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self._jobs.values()]

    async def cancel(self, job_id: str, *, timeout_s: float = 2.0) -> bool:
        rec = self._jobs.get(job_id)
        if rec is None or rec.task is None or rec.task.done():
            return False
        rec.task.cancel()
        try:
            await asyncio.wait_for(rec.task, timeout=max(0.1, float(timeout_s)))
        except (asyncio.CancelledError, TimeoutError):
            pass
        return True
