"""Persistent Alpaca HTTP adapter for smart-underworld/seestar_alp (real wire protocol, RTT tracking, fast-fail).

Wire contract (verified against ``seestar_alp/device/telescope.py`` & ``seestar_device.py``):
  * Control port ``:5555`` -> ``PUT /api/v1/telescope/{id}/action`` with form fields
    ``Action``, ``Parameters`` (JSON string), ``ClientID``, ``ClientTransactionID``.
  * Raw firmware RPCs go through ``Action=method_sync`` with ``Parameters={"method":..., "params":...}``.
  * Wrapper actions (``goto_target``, ``force_stop_goto``, ``adjust_focus``, ``start_stack``,
    ``play_sound``, scheduler actions ...) are sent directly; ``Value: false`` is treated as failure.
  * Live video comes from imaging port ``:7556`` MJPEG stream ``/{id}/vid`` (multipart boundary parsed
    so embedded EXIF thumbnails cannot truncate frames), with ``snapshot.jpg`` stack-only fallback.
Emergency ``stop()``/``park()`` bypass the offline cooldown so a dead imaging port can never block them.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

import httpx

from seestar_v2.config.settings import Settings
from seestar_v2.driver.normalize import extract_focus, firmware_error, normalize_device_state
from seestar_v2.safety.errors import ErrorCode, err, ok

_RETRY_STATUS = frozenset({502, 503, 504})

# Map user-friendly view modes onto exact ZWO Seestar firmware mode names
_FIRMWARE_VIEW_MODES: dict[str, str] = {
    "star": "star",
    "scenery": "scenery",
    "solar": "sun",
    "sun": "sun",
    "lunar": "moon",
    "moon": "moon",
}


def _extract_boundary(content_type: str) -> bytes | None:
    m = re.search(r'boundary="?([^";\s]+)"?', content_type, flags=re.IGNORECASE)
    if not m:
        return None
    raw = m.group(1).encode("ascii", errors="ignore")
    return raw if raw.startswith(b"--") else b"--" + raw


class AlpacaDriver:
    """Talks to seestar_alp (:5555 Alpaca API & :7556 imaging stream) via one persistent client."""

    name = "alpaca"

    def __init__(self, settings: Settings, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(
            timeout=settings.request_timeout_s,
            limits=httpx.Limits(max_keepalive_connections=6, max_connections=10),
            transport=transport,
        )
        self._ctrl_down_until = 0.0
        self._img_down_until = 0.0
        self.last_rtt_ms = 0.0  # control-port round trip only
        self.last_frame_ms = 0.0  # imaging-port frame fetch time
        self._txn_id = 0

    # ---- cooldown bookkeeping (control and imaging ports are tracked independently) ----
    def _next_txn(self) -> int:
        self._txn_id += 1
        return self._txn_id

    def _ctrl_is_down(self) -> bool:
        return time.monotonic() < self._ctrl_down_until

    def _img_is_down(self) -> bool:
        return time.monotonic() < self._img_down_until

    def _mark_ctrl_down(self) -> None:
        self._ctrl_down_until = time.monotonic() + self._settings.offline_cooldown_s

    def _mark_img_down(self) -> None:
        self._img_down_until = time.monotonic() + self._settings.offline_cooldown_s

    # ---- transport primitives ----
    async def _put(
        self,
        action: str,
        params: dict[str, Any] | None = None,
        *,
        force: bool = False,
        retry: bool = False,
    ) -> dict[str, Any]:
        if not force and self._ctrl_is_down():
            return err(
                ErrorCode.DEVICE_OFFLINE,
                f"seestar_alp at {self._settings.base_url} is in offline cooldown.",
                retryable=True,
                hint="Start seestar_alp root_app.py or switch SEESTAR_DRIVER=mock for offline testing.",
            )
        url = f"{self._settings.base_url}/api/v1/telescope/{self._settings.telescope_id}/action"
        attempts = 2 if retry else 1
        last: dict[str, Any] = err(ErrorCode.DEVICE_ERROR, "no attempt made")
        for attempt in range(attempts):
            payload = {
                "Action": action,
                "Parameters": json.dumps(params if params is not None else {}),
                "ClientID": 1,
                "ClientTransactionID": self._next_txn(),
            }
            t0 = time.monotonic()
            try:
                resp = await self._client.put(url, data=payload)
                self.last_rtt_ms = round((time.monotonic() - t0) * 1000.0, 2)
                if resp.status_code != 200:
                    last = err(ErrorCode.DEVICE_ERROR, f"HTTP {resp.status_code} from Alpaca.", retryable=True)
                    if retry and attempt + 1 < attempts and resp.status_code in _RETRY_STATUS:
                        continue
                    return last
                try:
                    data = resp.json()
                except ValueError:
                    return err(ErrorCode.DEVICE_ERROR, f"Non-JSON reply for action {action!r}.", retryable=False)
                if data.get("ErrorNumber", 0) != 0:
                    return err(
                        ErrorCode.DEVICE_ERROR,
                        str(data.get("ErrorMessage") or f"Alpaca ErrorNumber {data.get('ErrorNumber')}"),
                        retryable=False,
                    )
                value = data.get("Value")
                if value is False:
                    return err(
                        ErrorCode.DEVICE_ERROR,
                        f"seestar_alp action {action!r} returned False (mount busy or command rejected).",
                        retryable=True,
                    )
                fw = firmware_error(value)
                if fw:
                    return err(ErrorCode.DEVICE_ERROR, f"Firmware rejected {action}: {fw}", retryable=False)
                if isinstance(value, str):
                    low = value.lower()
                    if action == "create_schedule" or any(
                        tok in low for tok in ("still active", "not connected", "cannot be controlled", "device is busy", "error:")
                    ):
                        return err(ErrorCode.DEVICE_ERROR, f"seestar_alp rejected {action}: {value}", retryable=True)
                return ok(value=value, rtt_ms=self.last_rtt_ms)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                self._mark_ctrl_down()
                return err(ErrorCode.DEVICE_OFFLINE, f"Cannot reach seestar_alp: {exc}", retryable=True)
            except httpx.TimeoutException as exc:
                last = err(ErrorCode.TIMEOUT, f"Alpaca request timed out: {exc}", retryable=True)
                if retry and attempt + 1 < attempts:
                    continue
                return last
            except httpx.HTTPError as exc:
                return err(ErrorCode.DEVICE_ERROR, str(exc), retryable=False)
        return last

    async def _rpc(
        self,
        method: str,
        params: Any = None,
        *,
        force: bool = False,
        retry: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"method": method}
        if params is not None:
            body["params"] = params
        return await self._put("method_sync", body, force=force, retry=retry)

    # ---- generic escape hatches used by plugins (device_ops, scheduler, ...) ----
    async def call_method(self, method: str, params: Any = None, *, force: bool = False) -> dict[str, Any]:
        """Send any raw firmware RPC via ``method_sync``."""
        return await self._rpc(method, params, force=force)

    async def call_action(self, action: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send any seestar_alp wrapper action (``goto_target``, ``start_scheduler`` ...) directly."""
        return await self._put(action, params)

    # ---- typed driver API ----
    async def get_state(self) -> dict[str, Any]:
        res = await self._rpc("get_device_state", retry=True)
        if not res.get("ok"):
            return res
        val = res.get("value")
        if val is None:
            return err(ErrorCode.DEVICE_ERROR, "Empty device state (Value: null) from seestar_alp.", retryable=True)
        return ok(normalize_device_state(val, rtt_ms=self.last_rtt_ms))

    async def goto(self, target_name: str, ra: float, dec: float) -> dict[str, Any]:
        return await self._put(
            "goto_target",
            {"target_name": target_name, "ra": float(ra), "dec": float(dec), "is_j2000": False},
        )

    async def park(self) -> dict[str, Any]:
        return await self._rpc("scope_park", force=True)

    async def stop(self) -> dict[str, Any]:
        """Stop goto + stacking safely without triggering bare iscope_stop_view Sleep-mode side effect."""
        goto_res = await self._put("force_stop_goto", {}, force=True)
        if goto_res.get("code") == ErrorCode.DEVICE_OFFLINE:
            return goto_res
        stack_res = await self._rpc("iscope_stop_view", {"stage": "Stack"}, force=True)
        if goto_res.get("ok") or stack_res.get("ok"):
            return ok(stopped=True, force_stop_goto=goto_res, stop_stack=stack_res)
        return goto_res

    async def speed_move(self, angle_deg: int, speed: int, duration_s: float) -> dict[str, Any]:
        angle = int(round(angle_deg + self._settings.angle_offset_deg)) % 360
        return await self._rpc(
            "scope_speed_move",
            {"speed": int(speed), "angle": angle, "dur_sec": float(duration_s)},
        )

    async def set_view_mode(self, mode: str) -> dict[str, Any]:
        m = mode.strip().lower()
        if m == "wide":
            res = await self._rpc("set_setting", {"wide_cam": True})
            if res.get("ok"):
                return ok(view_mode="wide", via="set_setting.wide_cam")
            if res.get("code") == ErrorCode.DEVICE_OFFLINE:
                return res
            fallback = await self._rpc("iscope_start_view", {"mode": "scenery"})
            if fallback.get("ok"):
                return ok(view_mode="wide", via="iscope_start_view")
            return fallback
        fw_mode = _FIRMWARE_VIEW_MODES.get(m, m)
        await self._rpc("set_setting", {"wide_cam": False})
        res = await self._rpc("iscope_start_view", {"mode": fw_mode})
        return ok(view_mode=m, firmware_mode=fw_mode, via="iscope_start_view") if res.get("ok") else res

    async def adjust_focus(self, steps: int) -> dict[str, Any]:
        return await self._put("adjust_focus", {"steps": int(steps)})

    async def get_focus(self) -> dict[str, Any]:
        res = await self._rpc("get_focuser_position", retry=True)
        if not res.get("ok"):
            return res
        if res.get("value") is None:
            return err(ErrorCode.DEVICE_ERROR, "Empty focuser reply (Value: null) from seestar_alp.", retryable=True)
        pos = extract_focus(res)
        if pos is None:
            return err(ErrorCode.DEVICE_ERROR, f"Unparsable focuser reply: {res.get('value')!r}", retryable=True)
        return ok(focus_pos=pos, rtt_ms=self.last_rtt_ms)

    async def set_gain(self, gain: int) -> dict[str, Any]:
        return await self._rpc("set_control_value", ["gain", int(gain)])

    async def set_exposure(self, stack_ms: int, continuous_ms: int) -> dict[str, Any]:
        return await self._rpc(
            "set_setting",
            {"exp_ms": {"stack_l": int(stack_ms), "continuous": int(continuous_ms)}},
        )

    async def start_stack(self, gain: int, restart: bool = True) -> dict[str, Any]:
        return await self._put("start_stack", {"gain": int(gain), "restart": bool(restart)})

    async def set_heater(self, enabled: bool) -> dict[str, Any]:
        power = int(self._settings.heater_power_pct) if enabled else 0
        return await self._rpc("pi_output_set2", {"heater": {"state": bool(enabled), "value": power}})

    # ---- live video (imaging port) ----
    async def _frame_from_vid(self) -> tuple[bytes | None, str | None]:
        url = f"{self._settings.imaging_url}/{self._settings.telescope_id}/vid"
        buf = bytearray()
        try:
            timeout = httpx.Timeout(self._settings.frame_timeout_s)
            async with self._client.stream("GET", url, timeout=timeout) as resp:
                if resp.status_code != 200:
                    return None, f"HTTP {resp.status_code} from /vid"
                boundary = _extract_boundary(resp.headers.get("content-type", ""))
                async for chunk in resp.aiter_bytes(chunk_size=16384):
                    buf.extend(chunk)
                    if boundary:
                        # Multipart boundary-aware framing: safe even if JPEG contains EXIF thumbnail SOI/EOI
                        first = buf.find(boundary)
                        if first != -1:
                            hdr_end = buf.find(b"\r\n\r\n", first + len(boundary))
                            if hdr_end != -1:
                                payload_start = hdr_end + 4
                                next_b = buf.find(boundary, payload_start)
                                if next_b != -1:
                                    part = bytes(buf[payload_start:next_b]).strip(b"\r\n")
                                    soi = part.find(b"\xff\xd8")
                                    eoi = part.rfind(b"\xff\xd9")
                                    if soi != -1 and eoi > soi:
                                        return part[soi : eoi + 2], None
                                    del buf[:next_b]
                                    continue
                    else:
                        start = buf.find(b"\xff\xd8")
                        if start == -1:
                            if len(buf) > 4:
                                del buf[:-2]
                            continue
                        if start > 0:
                            del buf[:start]
                        end = buf.rfind(b"\xff\xd9")
                        if end > 2:
                            return bytes(buf[: end + 2]), None
                    if len(buf) > 8_000_000:
                        break
            # Stream closed after a single part without trailing boundary -> extract full SOI..last EOI
            soi = buf.find(b"\xff\xd8")
            eoi = buf.rfind(b"\xff\xd9")
            if soi != -1 and eoi > soi:
                return bytes(buf[soi : eoi + 2]), None
            return None, "vid stream ended without a complete JPEG frame"
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            self._mark_img_down()
            return None, f"unreachable: {exc}"
        except httpx.HTTPError as exc:
            return None, f"vid error: {exc}"

    async def _frame_from_snapshot(self) -> tuple[bytes | None, str | None]:
        url = f"{self._settings.imaging_url}/{self._settings.telescope_id}/snapshot.jpg"
        try:
            resp = await self._client.get(url, timeout=self._settings.frame_timeout_s)
            if resp.status_code == 200 and resp.content[:2] == b"\xff\xd8":
                return resp.content, None
            return None, f"HTTP {resp.status_code} from snapshot.jpg (only available while stacking)"
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            self._mark_img_down()
            return None, f"unreachable: {exc}"
        except httpx.HTTPError as exc:
            return None, f"snapshot error: {exc}"

    async def get_frame(self) -> tuple[bytes | None, str | None]:
        """Fetch one JPEG: live MJPEG ``/vid`` first, then ``snapshot.jpg`` (stack-only) as a fallback."""
        if self._img_is_down():
            return None, "offline_cooldown"
        src = self._settings.frame_source
        errors: list[str] = []
        t0 = time.monotonic()
        if src in ("auto", "vid"):
            frame, why = await self._frame_from_vid()
            if frame:
                self.last_frame_ms = round((time.monotonic() - t0) * 1000.0, 2)
                return frame, None
            errors.append(why or "vid failed")
            if self._img_is_down():
                return None, "; ".join(errors)
        if src in ("auto", "snapshot"):
            frame, why = await self._frame_from_snapshot()
            if frame:
                self.last_frame_ms = round((time.monotonic() - t0) * 1000.0, 2)
                return frame, None
            errors.append(why or "snapshot failed")
        return None, "; ".join(errors) or f"unknown frame_source {src!r}"

    async def close(self) -> None:
        await self._client.aclose()
