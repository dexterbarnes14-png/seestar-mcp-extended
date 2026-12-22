"""Thread-safe TTL memory + disk cache with deepcopy isolation, collision-free keys & stale-read fallback."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class TTLCache:
    """Fast two-tier cache: locked in-memory dict backed by atomic JSON files on disk."""

    def __init__(self, cache_dir: Path, default_ttl_s: float = 86_400.0, max_mem_entries: int = 256) -> None:
        self._dir = cache_dir
        self._default_ttl = float(default_ttl_s)
        self._max_mem_entries = max(16, int(max_mem_entries))
        self._mem: dict[str, tuple[float, Any]] = {}
        self._lock = threading.RLock()

    def _prune_mem(self, now: float) -> None:
        if len(self._mem) <= self._max_mem_entries:
            return
        expired = [k for k, (exp, _v) in self._mem.items() if exp <= now]
        for k in expired:
            self._mem.pop(k, None)
        while len(self._mem) > self._max_mem_entries:
            oldest_key = min(self._mem, key=lambda k: self._mem[k][0])
            self._mem.pop(oldest_key, None)

    def _file_for(self, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)[:48] or "k"
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
        return self._dir / f"{safe}_{digest}.json"

    def set(self, key: str, value: Any, ttl_s: float | None = None) -> None:
        now = time.time()
        if ttl_s is None or isinstance(ttl_s, bool) or not math.isfinite(float(ttl_s)):
            eff_ttl = self._default_ttl
        else:
            eff_ttl = float(ttl_s)
        exp = now + eff_ttl
        stored = copy.deepcopy(value)
        with self._lock:
            self._mem[key] = (exp, stored)
            self._prune_mem(now)
            try:
                self._dir.mkdir(parents=True, exist_ok=True)
                p = self._file_for(key)
                tmp = p.with_name(f"{p.stem}.{uuid.uuid4().hex[:8]}.tmp")
                tmp.write_text(json.dumps({"expires_at": exp, "value": stored}), encoding="utf-8")
                tmp.replace(p)
            except OSError:
                pass

    def get(self, key: str, allow_stale: bool = False) -> Any | None:
        now = time.time()
        with self._lock:
            hit = self._mem.get(key)
            if hit is not None:
                exp, val = hit
                if exp > now or allow_stale:
                    return copy.deepcopy(val)
            p = self._file_for(key)
            if not p.exists():
                return None
            try:
                payload = json.loads(p.read_text(encoding="utf-8"))
                exp = float(payload.get("expires_at", 0.0))
                val = payload.get("value")
                if exp > now or allow_stale:
                    self._mem[key] = (exp, copy.deepcopy(val))
                    return copy.deepcopy(val)
            except (OSError, ValueError, json.JSONDecodeError):
                return None
            return None
