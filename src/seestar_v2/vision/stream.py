"""Shared async frame ring buffer so multiple vision consumers share one telescope stream."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from seestar_v2.driver.protocol import ScopeDriver

try:
    import cv2 as _cv2
    import numpy as _np
except ImportError:  # optional vision extra
    _cv2 = None
    _np = None


def decode_jpeg_bgr(data: bytes) -> Any | None:
    """Decode JPEG bytes to a BGR ndarray (None if OpenCV is missing or the data is corrupt)."""
    if _cv2 is None or _np is None or not data:
        return None
    arr = _np.frombuffer(data, dtype=_np.uint8)
    return _cv2.imdecode(arr, _cv2.IMREAD_COLOR)


@dataclass(frozen=True)
class FramePacket:
    seq: int
    ts: float
    jpeg: bytes


class FrameRingBuffer:
    """Pulls frames once from ScopeDriver and serves all spotters/trackers with zero duplicate Wi-Fi load."""

    def __init__(self, driver: ScopeDriver, maxlen: int = 8) -> None:
        self._driver = driver
        self._buf: deque[FramePacket] = deque(maxlen=maxlen)
        self._seq = 0
        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._event = asyncio.Event()
        self.last_error: str | None = None

    def latest(self) -> FramePacket | None:
        return self._buf[-1] if self._buf else None

    async def pull_once(self) -> FramePacket | None:
        raw, err = await self._driver.get_frame()
        if not raw:
            self.last_error = err
            return None
        self.last_error = None
        self._seq += 1
        pkt = FramePacket(seq=self._seq, ts=time.monotonic(), jpeg=raw)
        self._buf.append(pkt)
        self._event.set()
        self._event.clear()
        return pkt

    async def wait_next(self, last_seq: int = 0, timeout_s: float = 1.0) -> FramePacket | None:
        cur = self.latest()
        if cur is not None and cur.seq > last_seq:
            return cur
        try:
            await asyncio.wait_for(self._event.wait(), timeout=timeout_s)
        except TimeoutError:
            return None
        cur = self.latest()
        return cur if cur is not None and cur.seq > last_seq else None

    def start(self, target_fps: float = 15.0) -> None:
        if self._running:
            return
        self._running = True
        interval = 1.0 / max(1.0, min(30.0, target_fps))

        async def _pump() -> None:
            while self._running:
                t0 = time.monotonic()
                await self.pull_once()
                sleep_s = interval - (time.monotonic() - t0)
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)

        self._task = asyncio.create_task(_pump())

    async def stop(self) -> None:
        self._running = False
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
