"""Lightweight in-memory pub/sub event bus for dashboards, watchdogs, and plugins."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict, deque
from collections.abc import Callable
from typing import Any


class EventBus:
    """Broadcasts typed events to async subscribers without blocking publishers."""

    def __init__(self, history_size: int = 100, *, on_publish: Callable[[dict[str, Any]], None] | None = None) -> None:
        self._subs: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)
        self._history: deque[dict[str, Any]] = deque(maxlen=history_size)
        self._on_publish = on_publish

    def set_on_publish(self, cb: Callable[[dict[str, Any]], None] | None) -> None:
        self._on_publish = cb

    def publish(self, event_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        evt = {
            "type": event_type,
            "ts": time.time(),
            "payload": payload or {},
        }
        self._history.append(evt)
        for key in (event_type, "*"):
            for q in list(self._subs.get(key, ())):
                if q.full():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    q.put_nowait(evt)
                except asyncio.QueueFull:
                    pass
        if self._on_publish is not None:
            try:
                self._on_publish(evt)
            except Exception:
                pass
        return evt

    def subscribe(self, event_type: str = "*", maxsize: int = 64) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        self._subs[event_type].append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]], event_type: str = "*") -> None:
        lst = self._subs.get(event_type)
        if lst and q in lst:
            lst.remove(q)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        return list(self._history)[-int(limit):]
