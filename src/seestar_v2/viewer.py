"""Pure READ-ONLY Live Viewer for Seestar MCP v2 (localhost:8765) powered by EventBus SSE push.

Strictly read-only: ZERO control endpoints, ZERO buttons.
Supports BOTH in-process sharing and standalone execution (``python -m seestar_v2.viewer``) via
atomic ``viewer_state.json`` bridging and on-demand throttled live frame pulls.
"""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from seestar_v2.context import AppContext, build_context

TRACK_BOX_TTL_S = 5.0
FRAME_REFRESH_MIN_S = 0.4
_TELE_MODES = frozenset({"tele", "star", "scenery", "solar", "sun", "lunar", "moon"})

VIEWER_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Seestar v2 — Live View (Read-Only)</title>
<style>
  :root { --bg:#dce3ec; --surface:#fff; --ink:#111827; --muted:#5b6574; --accent:#16a34a; --border:#c7d0dc; }
  *{box-sizing:border-box}
  body{margin:0;font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--ink);height:100vh;display:flex;flex-direction:column;overflow:hidden}
  .topbar{height:48px;background:var(--surface);border-bottom:1px solid var(--border);display:flex;align-items:center;justify-content:space-between;padding:0 18px;font-size:13px}
  .status{display:flex;align-items:center;gap:8px;font-weight:600}
  .dot{width:8px;height:8px;border-radius:50%;background:var(--accent)}
  .pill{background:#eef2f7;border:1px solid var(--border);border-radius:999px;padding:4px 10px;font-size:12px;color:var(--muted);font-weight:600}
  .stage{flex:1;position:relative;display:flex;align-items:center;justify-content:center;
    background-image:radial-gradient(#b8c3d1 1.1px,transparent 1.1px);background-size:20px 20px}
  .feed-wrap{position:relative;width:min(92vw,960px);aspect-ratio:16/9;background:#0f172a;border-radius:16px;overflow:hidden;box-shadow:0 16px 40px rgba(15,23,42,.18);display:flex;align-items:center;justify-content:center;color:#94a3b8;font-size:14px}
  #liveImg{width:100%;height:100%;object-fit:cover;display:none}
  #trackBox{position:absolute;border:2px solid #22c55e;border-radius:6px;box-shadow:0 0 0 1px rgba(0,0,0,.35);display:none;pointer-events:none}
  .plan-overlay{position:absolute;top:16px;right:16px;background:rgba(255,255,255,.94);border:1px solid var(--border);border-radius:12px;padding:10px 14px;min-width:220px;box-shadow:0 8px 24px rgba(15,23,42,.08);font-size:12px}
  .plan-overlay summary{cursor:pointer;font-weight:600;list-style:none}
  .plan-list{margin-top:8px;color:var(--muted);line-height:1.5}
</style>
</head>
<body>
  <div class="topbar">
    <div class="status"><span class="dot"></span><span id="statusText">Waiting for stream…</span></div>
    <div style="display:flex;gap:8px;align-items:center">
      <span class="pill" id="camPill">Wide · 43.5°</span>
      <span class="pill" id="locPill">default</span>
      <span class="pill">Read-Only</span>
    </div>
  </div>
  <div class="stage">
    <div class="feed-wrap">
      <img id="liveImg" alt="Live view" />
      <div id="placeholder">Stream offline — read-only viewer ready</div>
      <div id="trackBox"></div>
    </div>
    <details class="plan-overlay">
      <summary id="planSummary">Recent Events (0) ▾</summary>
      <div class="plan-list" id="planList">No events yet.</div>
    </details>
  </div>
<script>
const statusText = document.getElementById('statusText');
const camPill = document.getElementById('camPill');
const locPill = document.getElementById('locPill');
const trackBox = document.getElementById('trackBox');
const planSummary = document.getElementById('planSummary');
const planList = document.getElementById('planList');

function applyStatus(s){
  statusText.textContent = s.status_text || 'Idle';
  camPill.textContent = s.active_camera === 'tele' ? 'Telephoto · 3.0°' : 'Wide · 43.5°';
  locPill.textContent = s.location_label || 'default';
  if(s.tracking_box && s.tracking_box.length === 4){
    const [x,y,w,h] = s.tracking_box;
    trackBox.style.display = 'block';
    trackBox.style.left = (x*100)+'%';
    trackBox.style.top = (y*100)+'%';
    trackBox.style.width = (w*100)+'%';
    trackBox.style.height = (h*100)+'%';
  } else {
    trackBox.style.display = 'none';
  }
  const ev = s.events || [];
  planSummary.textContent = `Recent Events (${ev.length}) ▾`;
  planList.replaceChildren();
  if(!ev.length){
    planList.textContent = 'No events yet.';
  } else {
    for(const e of ev.slice(-6).reverse()){
      const row = document.createElement('div');
      row.appendChild(document.createTextNode('• '));
      const b = document.createElement('b');
      b.textContent = String(e.type || '');
      row.appendChild(b);
      planList.appendChild(row);
    }
  }
}

fetch('/api/status').then(r => r.json()).then(applyStatus).catch(()=>{});
const liveImg = document.getElementById('liveImg');
const placeholder = document.getElementById('placeholder');
liveImg.onload = () => { liveImg.style.display = 'block'; placeholder.style.display = 'none'; };
liveImg.onerror = () => { liveImg.style.display = 'none'; placeholder.style.display = 'block'; };
function refreshFrame(){ liveImg.src = '/api/frame?t=' + Date.now(); }
refreshFrame();
setInterval(refreshFrame, 1000);
const es = new EventSource('/api/stream');
es.onmessage = (msg) => {
  try { applyStatus(JSON.parse(msg.data)); } catch {}
};
</script>
</body>
</html>
"""


def _read_disk_viewer_state(ctx: AppContext) -> dict[str, Any]:
    p = ctx.viewer_state_path
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _event_ts(evt: dict[str, Any]) -> float:
    raw = evt.get("ts")
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return 0.0
    val = float(raw)
    return val if math.isfinite(val) else 0.0


def _sanitize_bbox_norm(box: Any) -> list[float] | None:
    if not isinstance(box, list) or len(box) != 4:
        return None
    vals: list[float] = []
    for x in box:
        if isinstance(x, bool) or not isinstance(x, int | float):
            return None
        fx = float(x)
        if not math.isfinite(fx):
            return None
        vals.append(max(0.0, min(1.0, fx)))
    nx, ny, nw, nh = vals
    nw = min(nw, 1.0 - nx)
    nh = min(nh, 1.0 - ny)
    if nw <= 0.0 or nh <= 0.0:
        return None
    return [round(nx, 4), round(ny, 4), round(nw, 4), round(nh, 4)]


def build_status_snapshot(ctx: AppContext) -> dict[str, Any]:
    st = ctx.state.load()
    recent = ctx.events.recent(limit=10)
    track = ctx.last_track

    # Cross-process bridge: always merge standalone viewer_state.json events & fallback track box
    disk = _read_disk_viewer_state(ctx)
    disk_events = disk.get("events")
    if isinstance(disk_events, list) and disk_events:
        seen_keys: set[tuple[Any, Any]] = set()
        merged: list[dict[str, Any]] = []
        for evt in (*recent, *disk_events):
            if not isinstance(evt, dict):
                continue
            key = (_event_ts(evt), evt.get("type"))
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append(evt)
        merged.sort(key=_event_ts)
        recent = merged[-10:]
    if track is None and isinstance(disk.get("last_track"), dict):
        track = disk["last_track"]

    last_cam = "wide"
    last_cam_ts = -1.0
    status_text = "Waiting for next target…"
    cam_found = False
    status_found = False
    for e in reversed(recent):
        etype = e.get("type")
        if not cam_found and etype == "camera_switched":
            raw_mode = str(e.get("payload", {}).get("mode", "wide")).strip().lower()
            last_cam = "tele" if raw_mode in _TELE_MODES else "wide"
            try:
                last_cam_ts = float(e.get("ts", 0.0))
            except (TypeError, ValueError):
                last_cam_ts = 0.0
            cam_found = True
        if not status_found and etype == "auto_parked":
            status_text = f"Parked ({e.get('payload', {}).get('reason', 'done')})"
            status_found = True
        elif not status_found and etype == "goto_completed":
            status_text = f"Targeting {e.get('payload', {}).get('target', '')}"
            status_found = True
        if cam_found and status_found:
            break

    tracking_box: list[float] | None = None
    if isinstance(track, dict):
        try:
            track_ts = float(track.get("ts", 0.0))
        except (TypeError, ValueError):
            track_ts = 0.0
        if math.isfinite(track_ts) and (time.time() - track_ts) <= TRACK_BOX_TTL_S:
            clean_box = _sanitize_bbox_norm(track.get("bbox_norm"))
            if clean_box is not None:
                tracking_box = clean_box
                cam_val = str(track.get("camera", "")).strip().lower()
                if track_ts >= last_cam_ts and (cam_val in ("wide", "tele") or cam_val in _TELE_MODES):
                    last_cam = "tele" if cam_val in _TELE_MODES else "wide"

    return {
        "read_only": True,
        "status_text": status_text,
        "active_camera": last_cam,
        "location_label": st.get("location_label", "default"),
        "tracking_box": tracking_box,
        "events": recent,
    }


class _PersistentLoopRunner:
    """Runs async frame pulls on ONE long-lived daemon event loop so HTTP/1.1 keep-alive pools never break."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()

    def _ensure_started(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and not self._loop.is_closed():
                return self._loop
            self._ready.clear()

            def _run() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._loop = loop
                self._ready.set()
                try:
                    loop.run_forever()
                finally:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    loop.close()

            self._thread = threading.Thread(target=_run, name="seestar-viewer-loop", daemon=True)
            self._thread.start()
            self._ready.wait(timeout=3.0)
            assert self._loop is not None
            return self._loop

    def run(self, coro: Any, *, timeout: float = 3.0) -> Any:
        loop = self._ensure_started()
        return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout=timeout)

    def close(self) -> None:
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
        if loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=2.0)


def _run_pull_sync(ctx: AppContext, runner: _PersistentLoopRunner | None = None) -> bytes | None:
    timeout_s = max(5.5, 2.0 * float(ctx.settings.frame_timeout_s) + 0.5)
    if runner is not None:
        pulled = runner.run(ctx.stream.pull_once(), timeout=timeout_s)
        return pulled.jpeg if pulled is not None else None
    try:
        asyncio.get_running_loop()
        in_loop = True
    except RuntimeError:
        in_loop = False
    if in_loop:
        with ThreadPoolExecutor(max_workers=1) as ex:
            pulled = ex.submit(lambda: asyncio.run(ctx.stream.pull_once())).result(timeout=timeout_s)
    else:
        pulled = asyncio.run(ctx.stream.pull_once())
    return pulled.jpeg if pulled is not None else None


def _fetch_latest_or_pull(
    ctx: AppContext,
    pull_lock: threading.Lock,
    last_pull: list[float],
    runner: _PersistentLoopRunner | None = None,
) -> bytes | None:
    pkt = ctx.stream.latest()
    now = time.monotonic()
    if pkt is not None and (now - pkt.ts) < FRAME_REFRESH_MIN_S:
        return pkt.jpeg
    with pull_lock:
        if (time.monotonic() - last_pull[0]) >= FRAME_REFRESH_MIN_S:
            last_pull[0] = time.monotonic()
            try:
                jpeg = _run_pull_sync(ctx, runner=runner)
                if jpeg is not None:
                    return jpeg
            except Exception:
                pass
    pkt = ctx.stream.latest()
    return pkt.jpeg if pkt is not None else None


class _ReusableDaemonHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_viewer_handler(
    ctx: AppContext,
    *,
    stop_event: threading.Event | None = None,
    loop_runner: _PersistentLoopRunner | None = None,
) -> type[BaseHTTPRequestHandler]:
    pull_lock = threading.Lock()
    last_pull = [0.0]
    shutdown_flag = stop_event or threading.Event()
    runner = loop_runner or _PersistentLoopRunner()

    class ViewerHandler(BaseHTTPRequestHandler):
        loop_runner = runner

        @classmethod
        def close_runner(cls) -> None:
            cls.loop_runner.close()

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = VIEWER_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/status":
                body = json.dumps(build_status_snapshot(ctx)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path.startswith("/api/frame"):
                jpeg = _fetch_latest_or_pull(ctx, pull_lock, last_pull, runner=runner)
                if jpeg is None:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpeg)))
                self.end_headers()
                self.wfile.write(jpeg)
                return
            if self.path == "/api/stream":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                last_payload = ""
                try:
                    while not shutdown_flag.is_set():
                        payload = json.dumps(build_status_snapshot(ctx))
                        if payload != last_payload:
                            self.wfile.write(f"data: {payload}\n\n".encode())
                            self.wfile.flush()
                            last_payload = payload
                        else:
                            self.wfile.write(b": keep-alive\n\n")
                            self.wfile.flush()
                        shutdown_flag.wait(1.0)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                return
            self.send_response(404)
            self.end_headers()

    return ViewerHandler


def serve_viewer(host: str = "127.0.0.1", port: int = 8765, ctx: AppContext | None = None) -> None:
    app_ctx = ctx or build_context()
    if ctx is None:
        # Standalone read-only viewer must never overwrite the live MCP server's viewer_state.json bridge
        app_ctx.events.set_on_publish(None)
    stop_event = threading.Event()
    runner = _PersistentLoopRunner()
    server = _ReusableDaemonHTTPServer(
        (host, port),
        make_viewer_handler(app_ctx, stop_event=stop_event, loop_runner=runner),
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.server_close()
        runner.close()


if __name__ == "__main__":
    serve_viewer()
