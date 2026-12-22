"""Direct low-latency UDP RTSP frame reader for Seestar (:4554) bypassing MJPEG re-encoding.

Usage:
    reader = FastRTSPReader("rtsp://<seestar_ip>:4554/stream")
    reader.start()
    frame, age_ms = reader.get_latest()
    reader.stop()

The reader runs a daemon thread that continuously calls ``cap.grab()`` so stale buffered
frames are dropped immediately, keeping glass-to-mount latency as low as possible.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

DEFAULT_FFMPEG_UDP_OPTS = "rtsp_transport;udp|max_delay;500000"
_ENV_LOCK = threading.Lock()


class FastRTSPReader:
    """Thread-safe zero-backlog RTSP reader using FFmpeg UDP transport."""

    def __init__(
        self,
        url: str,
        *,
        ffmpeg_opts: str = DEFAULT_FFMPEG_UDP_OPTS,
        reconnect_delay_s: float = 0.5,
        open_timeout_ms: int = 1500,
        read_timeout_ms: int = 1500,
    ) -> None:
        self.url = url.strip()
        self.ffmpeg_opts = ffmpeg_opts
        self.reconnect_delay_s = max(0.1, float(reconnect_delay_s))
        self.open_timeout_ms = max(250, int(open_timeout_ms))
        self.read_timeout_ms = max(250, int(read_timeout_ms))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._frame: Any | None = None
        self._frame_ts: float = 0.0
        self.frames_received: int = 0
        self.last_error: str = ""

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        if not self.url or _cv2 is None:
            self.last_error = "empty_url" if not self.url else "opencv_unavailable"
            return False
        if self.running:
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="seestar-rtsp-udp", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout_s: float = 3.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout_s)
        if t is None or not t.is_alive():
            self._thread = None

    def get_latest(self, *, max_age_ms: float = 2000.0) -> tuple[Any | None, float]:
        """Return ``(frame, age_ms)`` if a fresh frame is available, else ``(None, -1.0)``."""
        with self._lock:
            if self._frame is None:
                return None, -1.0
            age_ms = (time.monotonic() - self._frame_ts) * 1000.0
            if age_ms > max_age_ms:
                return None, age_ms
            return self._frame.copy(), round(age_ms, 2)

    def _open_capture(self) -> Any | None:
        if _cv2 is None:
            return None
        params: list[int] = []
        if hasattr(_cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            params.extend([_cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms])
        if hasattr(_cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            params.extend([_cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms])
        with _ENV_LOCK:
            prev_opts = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = self.ffmpeg_opts
            try:
                cap = _cv2.VideoCapture(self.url, _cv2.CAP_FFMPEG, params) if params else _cv2.VideoCapture(self.url, _cv2.CAP_FFMPEG)
            finally:
                if prev_opts is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = prev_opts
        if not cap.isOpened():
            cap.release()
            return None
        try:
            cap.set(_cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _loop(self) -> None:
        while not self._stop.is_set():
            cap = self._open_capture()
            if cap is None:
                self.last_error = f"failed_to_open:{self.url}"
                self._stop.wait(self.reconnect_delay_s)
                continue
            try:
                while not self._stop.is_set():
                    if not cap.grab():
                        self.last_error = "grab_failed"
                        break
                    ok, frame = cap.retrieve()
                    if not ok or frame is None:
                        continue
                    with self._lock:
                        self._frame = frame
                        self._frame_ts = time.monotonic()
                        self.frames_received += 1
                        self.last_error = ""
            finally:
                cap.release()
            if not self._stop.is_set():
                self._stop.wait(self.reconnect_delay_s)
