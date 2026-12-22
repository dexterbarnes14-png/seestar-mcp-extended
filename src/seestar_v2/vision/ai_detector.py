"""Optional tiny local AI detector (YOLO11n + ByteTrack) with adaptive multi-view Re-ID relocking.

Zero hard ML dependencies: ``ultralytics``/``torch`` are lazy-loaded only when ``detect()`` is called.
When not installed, the rest of Seestar MCP v2 runs cleanly on the existing Kalman + CV pipeline.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import cv2 as _cv2
    import numpy as _np
except ImportError:
    _cv2 = None
    _np = None

# Standard COCO class groupings for Seestar subjects
SUBJECT_CLASS_MAP: dict[str, set[str]] = {
    "bird": {"bird"},
    "airplane": {"airplane"},
    "plane": {"airplane"},
    "jet": {"airplane"},
    "dog": {"dog"},
    "pet": {"dog", "cat"},
    "cat": {"cat"},
    "person": {"person"},
    "human": {"person"},
    "me": {"person"},
    "car": {"car", "truck", "bus"},
    "auto": {"bird", "airplane", "dog", "cat", "person", "horse", "car"},
}


@dataclass
class Detection:
    cls_name: str
    conf: float
    bbox_xyxy: tuple[int, int, int, int]
    cx_norm: float
    cy_norm: float
    track_id: int | None = None
    reid_score: float = 0.0


@dataclass
class PickResult:
    detection: Detection | None
    relocked: bool = False
    record_updated: bool = False
    rejected_decoys: int = 0


def crop_box(frame: Any, bbox_xyxy: tuple[int, int, int, int]) -> Any | None:
    if frame is None or getattr(frame, "size", 0) == 0:
        return None
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))
    crop = frame[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def compute_appearance_sig(crop: Any) -> list[float] | None:
    """Compute a lighting-resilient normalized 2-zone HSV histogram signature for fast Re-ID matching."""
    if _cv2 is None or _np is None or crop is None or getattr(crop, "size", 0) == 0:
        return None
    bgr = _cv2.cvtColor(crop, _cv2.COLOR_GRAY2BGR) if crop.ndim == 2 else crop
    hsv = _cv2.cvtColor(_cv2.resize(bgr, (64, 64), interpolation=_cv2.INTER_AREA), _cv2.COLOR_BGR2HSV)
    parts = []
    for zone in (hsv[:32, :, :], hsv[32:, :, :]):
        # Weight Hue > Saturation > Value so sun->shade brightness shifts don't break relocking
        h_hist = _cv2.calcHist([zone], [0], None, [18], [0, 180]).flatten()
        s_hist = _cv2.calcHist([zone], [1], None, [8], [0, 256]).flatten()
        v_hist = _cv2.calcHist([zone], [2], None, [8], [0, 256]).flatten()
        h_hist = h_hist / (float(h_hist.sum()) + 1e-6) * 0.55
        s_hist = s_hist / (float(s_hist.sum()) + 1e-6) * 0.30
        v_hist = v_hist / (float(v_hist.sum()) + 1e-6) * 0.15
        parts.extend([h_hist, s_hist, v_hist])
    vec = _np.concatenate(parts).astype(_np.float32)
    norm = float(_np.linalg.norm(vec))
    if norm <= 1e-6:
        return None
    return (vec / norm).tolist()


def cosine_sim(sig_a: list[float], sig_b: list[float]) -> float:
    """Cosine similarity (0.0..1.0) between two unit-normalized appearance signatures."""
    if len(sig_a) != len(sig_b) or not sig_a:
        return 0.0
    if _np is not None:
        a = _np.asarray(sig_a, dtype=_np.float32)
        b = _np.asarray(sig_b, dtype=_np.float32)
        return float(max(0.0, min(1.0, float(_np.dot(a, b)))))
    dot = sum(x * y for x, y in zip(sig_a, sig_b, strict=False))
    return float(max(0.0, min(1.0, dot)))


def _clean_sig(raw: Any) -> list[float] | None:
    if not isinstance(raw, list) or not raw:
        return None
    out: list[float] = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, int | float):
            return None
        fx = float(x)
        if not (fx == fx and abs(fx) != float("inf")):
            return None
        out.append(fx)
    return out


def _clean_float(raw: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(raw, bool):
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    if not (val == val and abs(val) != float("inf")):
        return default
    return max(lo, min(hi, val))


def _clean_int(raw: Any, default: int, lo: int, hi: int) -> int:
    if isinstance(raw, bool):
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, val))


@dataclass
class TargetReID:
    """Adaptive multi-view appearance record: anchor + EMA running mean + rolling diverse view gallery.

    Updates gently only on high-confidence confirmed frames so the record improves across
    lighting shifts and body angles without ever drifting onto trees, sky, or decoys.
    """

    label: str = ""
    cls_name: str = ""
    relock_threshold: float = 0.72
    ema_alpha: float = 0.12
    ema_min_conf: float = 0.55
    max_gallery: int = 8
    novelty_max_sim: float = 0.94  # store a new gallery view only if it adds fresh angle/lighting info
    anchor_sig: list[float] | None = None
    ema_sig: list[float] | None = None
    gallery: list[list[float]] = field(default_factory=list)
    updates_count: int = 0

    @property
    def is_locked(self) -> bool:
        return self.anchor_sig is not None

    def reset(self) -> None:
        self.label = ""
        self.cls_name = ""
        self.anchor_sig = None
        self.ema_sig = None
        self.gallery.clear()
        self.updates_count = 0

    def lock(self, crop: Any, *, cls_name: str = "", label: str = "") -> bool:
        sig = compute_appearance_sig(crop)
        if sig is None:
            return False
        self.cls_name = cls_name.lower().strip()
        self.label = label.strip() or self.cls_name
        self.anchor_sig = list(sig)
        self.ema_sig = list(sig)
        self.gallery = [list(sig)]
        self.updates_count = 1
        return True

    def match(self, crop: Any) -> float:
        """Return best cosine similarity across anchor, EMA mean, and rolling multi-view gallery."""
        if not self.is_locked:
            return 0.0
        sig = compute_appearance_sig(crop)
        if sig is None:
            return 0.0
        return self.match_sig(sig)

    def match_sig(self, sig: list[float]) -> float:
        if not self.is_locked:
            return 0.0
        refs: list[list[float]] = []
        if self.anchor_sig is not None:
            refs.append(self.anchor_sig)
        if self.ema_sig is not None:
            refs.append(self.ema_sig)
        refs.extend(self.gallery)
        return max((cosine_sim(sig, r) for r in refs), default=0.0)

    def update(self, crop: Any, *, conf: float = 1.0) -> bool:
        """Adaptively refine the saved record from a high-confidence confirmed view (anti-drift gated)."""
        if not self.is_locked or conf < self.ema_min_conf:
            return False
        sig = compute_appearance_sig(crop)
        if sig is None:
            return False
        # Anti-drift: never blend a view that looks completely unlike the locked target
        sim = self.match_sig(sig)
        if sim < self.relock_threshold:
            return False

        # Gentle EMA update against current running mean
        if self.ema_sig is not None and _np is not None:
            a = self.ema_alpha
            blended = (1.0 - a) * _np.asarray(self.ema_sig, dtype=_np.float32) + a * _np.asarray(sig, dtype=_np.float32)
            n = float(_np.linalg.norm(blended))
            if n > 1e-6:
                self.ema_sig = (blended / n).tolist()

        # Store genuinely fresh view angles/lighting into rolling multi-view gallery
        max_gallery_sim = max((cosine_sim(sig, g) for g in self.gallery), default=0.0)
        if max_gallery_sim < self.novelty_max_sim:
            self.gallery.append(sig)
            if len(self.gallery) > self.max_gallery:
                # Keep index 0 (original lock view) and evict oldest subsequent angle
                self.gallery.pop(1)

        self.updates_count += 1
        return True

    def summary(self) -> dict[str, Any]:
        return {
            "locked": self.is_locked,
            "label": self.label,
            "cls_name": self.cls_name,
            "gallery_views": len(self.gallery),
            "max_gallery": self.max_gallery,
            "updates_count": self.updates_count,
            "relock_threshold": self.relock_threshold,
        }

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "label": self.label,
            "cls_name": self.cls_name,
            "relock_threshold": self.relock_threshold,
            "ema_alpha": self.ema_alpha,
            "ema_min_conf": self.ema_min_conf,
            "max_gallery": self.max_gallery,
            "anchor_sig": self.anchor_sig,
            "ema_sig": self.ema_sig,
            "gallery": self.gallery,
            "updates_count": self.updates_count,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> TargetReID:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        if not isinstance(data, dict):
            return cls()
        anchor = _clean_sig(data.get("anchor_sig"))
        ema = _clean_sig(data.get("ema_sig")) or (list(anchor) if anchor is not None else None)
        raw_gallery = data.get("gallery")
        gallery = [s for s in (_clean_sig(g) for g in raw_gallery) if s is not None] if isinstance(raw_gallery, list) else []
        if anchor is None:
            gallery = []
            ema = None
        return cls(
            label=str(data.get("label", "")),
            cls_name=str(data.get("cls_name", "")),
            relock_threshold=_clean_float(data.get("relock_threshold"), 0.72, 0.3, 1.0),
            ema_alpha=_clean_float(data.get("ema_alpha"), 0.12, 0.0, 1.0),
            ema_min_conf=_clean_float(data.get("ema_min_conf"), 0.55, 0.0, 1.0),
            max_gallery=_clean_int(data.get("max_gallery"), 8, 1, 64),
            anchor_sig=anchor,
            ema_sig=ema,
            gallery=gallery,
            updates_count=_clean_int(data.get("updates_count"), 0, 0, 10_000_000),
        )


class OptionalAIDetector:
    """Lazy-loaded 3-tier YOLO11 cascade (n@320 scout, s@416 verifier, m@640 recovery) + adaptive Re-ID."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        *,
        verifier_model_name: str = "yolo11s.pt",
        confirm_model_name: str = "yolo11m.pt",
        fast_imgsz: int = 320,
        verifier_imgsz: int = 416,
        confirm_imgsz: int = 640,
        verify_conf_floor: float = 0.55,
        verify_every_n_frames: int = 20,
        conf_threshold: float = 0.35,
        tracker_cfg: str = "bytetrack.yaml",
        relock_threshold: float = 0.72,
    ) -> None:
        self.model_name = model_name
        self.verifier_model_name = verifier_model_name
        self.confirm_model_name = confirm_model_name
        self.fast_imgsz = fast_imgsz
        self.verifier_imgsz = verifier_imgsz
        self.confirm_imgsz = confirm_imgsz
        self.verify_conf_floor = verify_conf_floor
        self.verify_every_n_frames = max(1, int(verify_every_n_frames))
        self.conf_threshold = conf_threshold
        self.tracker_cfg = tracker_cfg
        self._models: OrderedDict[str, Any] = OrderedDict()
        self._infer_lock = threading.RLock()
        self.max_resident_models = 3  # keep n.onnx + s.pt + m.pt warm (~67 MB) to avoid recovery reload stalls
        self.reid = TargetReID(relock_threshold=relock_threshold)
        self.locked_track_id: int | None = None
        self.locked_class: str = ""
        self._awaiting_track_id_bind: bool = False
        self.relocks_count: int = 0
        self.frame_count: int = 0
        self.last_conf: float = 1.0
        self.last_tier: str = "scout_n320"
        self.last_tier_reason: str = "init"
        self.tier_calls: dict[str, int] = {
            "scout_n320": 0,
            "verifier_s416": 0,
            "confirm_m640": 0,
        }

    def _prefer_onnx(self, path: Path) -> Path:
        """Auto-prefer sibling .onnx model when onnxruntime is installed for faster CPU inference."""
        if path.suffix.lower() == ".pt" and importlib.util.find_spec("onnxruntime") is not None:
            onnx_candidate = path.with_suffix(".onnx")
            if onnx_candidate.exists():
                return onnx_candidate.resolve()
        return path.resolve()

    def _resolve_tier_path(self, tier_model: str) -> Path | None:
        p = Path(tier_model)
        if p.is_absolute():
            return self._prefer_onnx(p) if p.exists() else None
        # Check project root (seestar-mcp-v2/) beside src/ FIRST so stray CWD files never hijack loading
        proj_p = Path(__file__).resolve().parents[3] / tier_model
        if proj_p.exists():
            return self._prefer_onnx(proj_p)
        if p.exists():
            return self._prefer_onnx(p)
        return None

    def available_tiers(self) -> dict[str, str | None]:
        """Return resolved local paths for each tier without loading torch/ultralytics."""
        return {
            "scout_n320": str(self._resolve_tier_path(self.model_name)) if self._resolve_tier_path(self.model_name) else None,
            "verifier_s416": str(self._resolve_tier_path(self.verifier_model_name)) if self._resolve_tier_path(self.verifier_model_name) else None,
            "confirm_m640": str(self._resolve_tier_path(self.confirm_model_name)) if self._resolve_tier_path(self.confirm_model_name) else None,
        }

    def is_available(self) -> dict[str, Any]:
        """Zero-cost availability check (never imports torch or ultralytics at startup)."""
        has_ultra = importlib.util.find_spec("ultralytics") is not None
        if has_ultra:
            return {
                "available": True,
                "backend": "ultralytics",
                "model_name": self.model_name,
                "tiers": self.available_tiers(),
                "tracker": self.tracker_cfg,
                "reason": "ready",
            }
        return {
            "available": False,
            "backend": "fallback_cv",
            "model_name": self.model_name,
            "tiers": self.available_tiers(),
            "tracker": self.tracker_cfg,
            "reason": "Optional package 'ultralytics' not installed (pip install '.[ai]').",
        }

    def choose_tier(
        self,
        *,
        tracker_state: str = "holding",
        last_conf: float | None = None,
        mode: str = "auto",
        stationary: bool = False,
    ) -> tuple[str, str, int, str]:
        """Choose best (tier_key, model_name, imgsz, reason) for speed vs recovery reliability."""
        conf = self.last_conf if last_conf is None else last_conf
        m = mode.strip().lower()
        tiers = self.available_tiers()

        if m == "fast":
            return "scout_n320", self.model_name, self.fast_imgsz, "forced_fast"
        if m == "verifier":
            if tiers["verifier_s416"]:
                return "verifier_s416", self.verifier_model_name, self.verifier_imgsz, "forced_verifier"
            return "scout_n320", self.model_name, self.fast_imgsz, "verifier_missing_fallback"
        if m in ("confirm", "accurate"):
            if tiers["confirm_m640"]:
                return "confirm_m640", self.confirm_model_name, self.confirm_imgsz, "forced_confirm"
            if tiers["verifier_s416"]:
                return "verifier_s416", self.verifier_model_name, self.verifier_imgsz, "confirm_missing_fallback_s"
            return "scout_n320", self.model_name, self.fast_imgsz, "confirm_missing_fallback_n"

        # Auto cascade: speed on locked frames, stronger models for acquisition, dips, and recovery
        if tracker_state == "holding" and self.reid.is_locked:
            if tiers["confirm_m640"]:
                return "confirm_m640", self.confirm_model_name, self.confirm_imgsz, "out_of_frame_recovery"
            if tiers["verifier_s416"]:
                return "verifier_s416", self.verifier_model_name, self.verifier_imgsz, "out_of_frame_recovery_s"
        if stationary and tiers["confirm_m640"]:
            return "confirm_m640", self.confirm_model_name, self.confirm_imgsz, "stationary_confirm"
        if not self.reid.is_locked or tracker_state == "coasting":
            if tiers["verifier_s416"]:
                return "verifier_s416", self.verifier_model_name, self.verifier_imgsz, (
                    "initial_acquire" if not self.reid.is_locked else "coasting_relock"
                )
        if conf < self.verify_conf_floor and tiers["verifier_s416"]:
            return "verifier_s416", self.verifier_model_name, self.verifier_imgsz, "low_confidence"
        if self.frame_count > 0 and self.frame_count % self.verify_every_n_frames == 0 and tiers["verifier_s416"]:
            return "verifier_s416", self.verifier_model_name, self.verifier_imgsz, "periodic_reid_refresh"
        return "scout_n320", self.model_name, self.fast_imgsz, "fast_locked_track"

    def _redirect_ultralytics_logger(self) -> None:
        """Keep Ultralytics/ONNX log lines off stdout so MCP stdio JSON-RPC never breaks."""
        try:
            from ultralytics.utils import LOGGER

            for h in getattr(LOGGER, "handlers", ()):
                if hasattr(h, "setStream"):
                    h.setStream(sys.stderr)
        except Exception:
            pass

    def _ensure_model(self, model_name: str | None = None) -> Any:
        with self._infer_lock:
            name = model_name or self.model_name
            resolved = self._resolve_tier_path(name)
            key = str(resolved) if resolved is not None else name
            if key in self._models:
                self._models.move_to_end(key)
                return self._models[key]
            if importlib.util.find_spec("ultralytics") is None:
                return None
            with contextlib.redirect_stdout(sys.stderr):
                from ultralytics import YOLO  # lazy import only on actual detection call

                self._redirect_ultralytics_logger()
                while len(self._models) >= max(1, self.max_resident_models):
                    self._models.popitem(last=False)  # evict least-recently-used model
                self._models[key] = YOLO(key, task="detect") if key.lower().endswith(".onnx") else YOLO(key)
            return self._models[key]

    def reset_all(self) -> None:
        with self._infer_lock:
            self.reset_track_id()
            self._awaiting_track_id_bind = False
            self.locked_class = ""
            self.relocks_count = 0
            self.frame_count = 0
            self.last_conf = 1.0
            self.last_tier = "scout_n320"
            self.last_tier_reason = "reset"
            self.tier_calls = {k: 0 for k in self.tier_calls}
            self.reid.reset()

    def reset_track_id(self) -> None:
        """Clear ByteTrack state on lens switch (wide<->tele) while keeping the Re-ID record alive.

        Resets both our locked id and Ultralytics' internal tracker so stale boxes from the previous
        field of view (a ~14x optical jump) can never be associated with the new view.
        """
        with self._infer_lock:
            self.locked_track_id = None
            self._awaiting_track_id_bind = False
            for model in self._models.values():
                predictor = getattr(model, "predictor", None)
                for trk in (getattr(predictor, "trackers", None) or []):
                    reset = getattr(trk, "reset", None)
                    if callable(reset):
                        try:
                            reset()
                        except Exception:  # tracker internals vary by Ultralytics version
                            continue

    def best_for_subject(self, detections: list[Detection], subject_type: str = "auto") -> Detection | None:
        """Highest-confidence detection whose class matches ``subject_type`` (None if there is none)."""
        allowed = SUBJECT_CLASS_MAP.get(subject_type.lower().strip(), SUBJECT_CLASS_MAP["auto"])
        matches = [d for d in detections if d.cls_name.lower() in allowed]
        return max(matches, key=lambda d: d.conf) if matches else None

    def detect(
        self,
        frame: Any,
        *,
        model_name: str | None = None,
        imgsz: int | None = None,
        persist_track: bool = True,
    ) -> list[Detection]:
        """Run optional YOLO11 (+ ByteTrack when persist_track=True) on a BGR frame; thread-safe."""
        with self._infer_lock:
            model = self._ensure_model(model_name)
            if model is None or frame is None or getattr(frame, "size", 0) == 0:
                return []
            h, w = frame.shape[:2]
            with contextlib.redirect_stdout(sys.stderr):
                self._redirect_ultralytics_logger()
                if persist_track:
                    kwargs: dict[str, Any] = {
                        "persist": True,
                        "conf": self.conf_threshold,
                        "tracker": self.tracker_cfg,
                        "verbose": False,
                    }
                    if imgsz is not None:
                        kwargs["imgsz"] = int(imgsz)
                    results = model.track(frame, **kwargs)
                else:
                    kwargs = {"conf": self.conf_threshold, "verbose": False}
                    if imgsz is not None:
                        kwargs["imgsz"] = int(imgsz)
                    results = model.predict(frame, **kwargs)
            out: list[Detection] = []
            if not results:
                return out
            boxes = getattr(results[0], "boxes", None)
            if boxes is None:
                return out
            names = getattr(results[0], "names", {}) or {}
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                cls_idx = int(box.cls[0].item())
                cls_name = str(names.get(cls_idx, cls_idx)).lower()
                conf = float(box.conf[0].item())
                tid = int(box.id[0].item()) if getattr(box, "id", None) is not None else None
                out.append(
                    Detection(
                        cls_name=cls_name,
                        conf=conf,
                        bbox_xyxy=(x1, y1, x2, y2),
                        cx_norm=((x1 + x2) / 2.0) / max(1, w),
                        cy_norm=((y1 + y2) / 2.0) / max(1, h),
                        track_id=tid,
                    )
                )
            return out

    def detect_stateless(self, frame: Any, *, mode: str = "fast") -> list[Detection]:
        """Run detection without touching ByteTrack or Re-ID state (for wildlife_spot/plane_intercept)."""
        with self._infer_lock:
            _tier, model_name, imgsz, _reason = self.choose_tier(tracker_state="locked", mode=mode)
            return self.detect(frame, model_name=model_name, imgsz=imgsz, persist_track=False)

    def detect_smart(
        self,
        frame: Any,
        *,
        tracker_state: str = "holding",
        mode: str = "auto",
        stationary: bool = False,
    ) -> tuple[list[Detection], str, str]:
        """Pick the optimal YOLO tier automatically and return (detections, tier_key, reason)."""
        with self._infer_lock:
            self.frame_count += 1
            tier_key, model_name, imgsz, reason = self.choose_tier(
                tracker_state=tracker_state,
                mode=mode,
                stationary=stationary,
            )
            self.last_tier = tier_key
            self.last_tier_reason = reason
            self.tier_calls[tier_key] = self.tier_calls.get(tier_key, 0) + 1
            # Run persistent ByteTrack only on the primary scout tier so secondary tiers never
            # maintain competing/divergent track ID spaces (they match via adaptive Re-ID instead).
            persist = tier_key == "scout_n320"
            dets = self.detect(frame, model_name=model_name, imgsz=imgsz, persist_track=persist)
            return dets, tier_key, reason

    def lock_from_detection(self, frame: Any, det: Detection, *, label: str = "") -> bool:
        crop = crop_box(frame, det.bbox_xyxy)
        ok_lock = self.reid.lock(crop, cls_name=det.cls_name, label=label or det.cls_name)
        if ok_lock:
            self.locked_track_id = det.track_id
            self._awaiting_track_id_bind = det.track_id is None
            self.locked_class = det.cls_name
        return ok_lock

    def pick_target(
        self,
        frame: Any,
        detections: list[Detection],
        *,
        subject_type: str = "auto",
    ) -> PickResult:
        """Select best target: ByteTrack ID first, adaptive Re-ID relock second, reject decoys."""
        allowed = SUBJECT_CLASS_MAP.get(subject_type.lower().strip(), SUBJECT_CLASS_MAP["auto"])
        candidates = [d for d in detections if d.cls_name.lower() in allowed]
        if not candidates:
            return PickResult(detection=None)

        # 1. Exact persistent ByteTrack ID match -> stay locked & adaptively update appearance record
        if self.locked_track_id is not None:
            for d in candidates:
                if d.track_id == self.locked_track_id:
                    crop = crop_box(frame, d.bbox_xyxy)
                    if self.reid.is_locked and crop is not None:
                        d.reid_score = self.reid.match(crop)
                        updated = self.reid.update(crop, conf=d.conf)
                    else:
                        updated = False
                    return PickResult(detection=d, relocked=False, record_updated=updated)

        # 2. If we have an adaptive Re-ID record -> score every candidate and relock if confident
        if self.reid.is_locked:
            best: Detection | None = None
            best_score = -1.0
            for d in candidates:
                if self.locked_class and d.cls_name.lower() != self.locked_class:
                    continue
                crop = crop_box(frame, d.bbox_xyxy)
                score = self.reid.match(crop)
                d.reid_score = score
                if score > best_score:
                    best_score = score
                    best = d
            if best is not None and best_score >= self.reid.relock_threshold:
                is_real_relock = False
                if best.track_id is None:
                    # If already locked on a persistent ID, stateless verifier refresh keeps that ID.
                    # If locked_track_id is None and not awaiting initial bind, this IS a real recovery relock.
                    if self.locked_track_id is None and not self._awaiting_track_id_bind:
                        self.relocks_count += 1
                        is_real_relock = True
                        self._awaiting_track_id_bind = True
                elif self._awaiting_track_id_bind:
                    # Bind first persistent ByteTrack ID without double-counting the relock
                    self.locked_track_id = best.track_id
                    self._awaiting_track_id_bind = False
                else:
                    self.locked_track_id = best.track_id
                    self.relocks_count += 1
                    is_real_relock = True
                crop = crop_box(frame, best.bbox_xyxy)
                updated = self.reid.update(crop, conf=best.conf)
                return PickResult(detection=best, relocked=is_real_relock, record_updated=updated)
            return PickResult(detection=None, rejected_decoys=len(candidates))

        # 3. Initial lock (no record yet) -> pick highest-confidence candidate & create record
        best = max(candidates, key=lambda d: d.conf)
        self.lock_from_detection(frame, best, label=subject_type if subject_type != "auto" else best.cls_name)
        return PickResult(detection=best, relocked=False, record_updated=True)

    def status(self) -> dict[str, Any]:
        return {
            "ai": self.is_available(),
            "locked_track_id": self.locked_track_id,
            "locked_class": self.locked_class,
            "relocks_count": self.relocks_count,
            "last_tier": self.last_tier,
            "last_tier_reason": self.last_tier_reason,
            "tier_calls": dict(self.tier_calls),
            "reid": self.reid.summary(),
        }
