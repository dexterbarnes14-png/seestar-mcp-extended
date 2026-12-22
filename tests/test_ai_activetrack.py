"""Offline tests for optional AI ActiveTrack detector & adaptive multi-view Re-ID relocking."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from seestar_v2.vision import Detection, DJIActiveTracker, OptionalAIDetector, TargetReID


def _make_scene(
    *,
    dog_a: tuple[int, int, int, int] | None = None,
    dog_b: tuple[int, int, int, int] | None = None,
    bird: tuple[int, int, int, int] | None = None,
    shade: float = 1.0,
) -> np.ndarray:
    """Create a synthetic garden scene with distinct warm-tan target A, blue-grey decoy B, and dark bird."""
    frame = np.full((360, 640, 3), (45, 75, 45), dtype=np.uint8)
    if dog_a is not None:
        x1, y1, x2, y2 = dog_a
        mid = (y1 + y2) // 2
        upper = tuple(int(c * shade) for c in (55, 145, 225))
        lower = tuple(int(c * shade) for c in (40, 110, 190))
        cv2.rectangle(frame, (x1, y1), (x2, mid), upper, -1)
        cv2.rectangle(frame, (x1, mid), (x2, y2), lower, -1)
    if dog_b is not None:
        x1, y1, x2, y2 = dog_b
        mid = (y1 + y2) // 2
        cv2.rectangle(frame, (x1, y1), (x2, mid), (210, 110, 45), -1)
        cv2.rectangle(frame, (x1, mid), (x2, y2), (170, 90, 35), -1)
    if bird is not None:
        x1, y1, x2, y2 = bird
        cv2.rectangle(frame, (x1, y1), (x2, y2), (20, 20, 20), -1)
    return frame


def run_all() -> None:
    det = OptionalAIDetector(relock_threshold=0.72)

    # 1. Zero-dependency safety
    avail = det.is_available()
    assert isinstance(avail, dict) and "available" in avail and "backend" in avail
    print(f"[PASS] 1. Optional backend check safe (available={avail['available']}, backend={avail['backend']})")

    # 2. Initial lock + class separation (dog ignores bird & airplane)
    box_a = (200, 150, 300, 250)
    box_bird = (50, 40, 90, 80)
    f1 = _make_scene(dog_a=box_a, bird=box_bird)
    d1 = det.pick_target(
        f1,
        [
            Detection("bird", 0.99, box_bird, 0.11, 0.17, track_id=1),
            Detection("airplane", 0.95, (400, 20, 460, 60), 0.67, 0.11, track_id=2),
            Detection("dog", 0.88, box_a, 0.39, 0.56, track_id=10),
        ],
        subject_type="dog",
    )
    assert d1.detection is not None and d1.detection.cls_name == "dog" and d1.detection.track_id == 10
    assert det.reid.is_locked is True and det.reid.updates_count == 1
    print("[PASS] 2. Class separation & initial Re-ID lock verified")

    # 3. Adaptive record update across lighting shift (sun -> shade), rejecting low-conf frames
    f2 = _make_scene(dog_a=box_a, shade=0.78)
    d2_low = det.pick_target(f2, [Detection("dog", 0.30, box_a, 0.39, 0.56, track_id=10)], subject_type="dog")
    assert d2_low.record_updated is False
    d2_ok = det.pick_target(f2, [Detection("dog", 0.90, box_a, 0.39, 0.56, track_id=10)], subject_type="dog")
    assert d2_ok.record_updated is True and det.reid.updates_count == 2
    assert det.reid.summary()["gallery_views"] >= 1
    print("[PASS] 3. Adaptive multi-view Re-ID updates on confident lighting shifts (ignores low-conf)")

    # 4. Out-of-view -> coasting -> holding -> reject decoy -> automatic relock on original target
    tracker = DJIActiveTracker(subject_type="dog")
    tracker.step(detected=True, meas_cx=0.39, meas_cy=0.56, dt=0.066)
    d_miss = tracker.step(detected=False, dt=0.2)
    assert d_miss.state == "coasting"
    d_hold = tracker.step(detected=False, dt=5.0)
    assert d_hold.state == "holding"

    det.reset_track_id()
    box_b = (320, 150, 420, 250)
    f_decoy = _make_scene(dog_b=box_b)
    d_decoy = det.pick_target(
        f_decoy,
        [Detection("dog", 0.93, box_b, 0.58, 0.56, track_id=25)],
        subject_type="dog",
    )
    assert d_decoy.detection is None and d_decoy.rejected_decoys == 1
    print("[PASS] 4. Decoy rejected while target out of view (stays in holding)")

    box_a_back = (460, 160, 560, 260)
    f_back = _make_scene(dog_a=box_a_back, dog_b=box_b, shade=0.90)
    d_relock = det.pick_target(
        f_back,
        [
            Detection("dog", 0.94, box_b, 0.58, 0.56, track_id=25),
            Detection("dog", 0.87, box_a_back, 0.80, 0.58, track_id=31),
        ],
        subject_type="dog",
    )
    assert d_relock.detection is not None and d_relock.detection.track_id == 31
    assert d_relock.relocked is True and det.relocks_count == 1
    dec_back = tracker.step(detected=True, meas_cx=d_relock.detection.cx_norm, meas_cy=d_relock.detection.cy_norm)
    assert dec_back.state == "locked"
    print(f"[PASS] 5. Original target auto-relocked with new track ID (reid_score={d_relock.detection.reid_score:.3f})")

    # 6. Save/load Re-ID record persistence across sessions
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "target_reid.json"
        det.reid.save(p)
        loaded = TargetReID.load(p)
        assert loaded.is_locked is True and loaded.cls_name == "dog"
        assert loaded.updates_count == det.reid.updates_count
        assert len(loaded.gallery) == len(det.reid.gallery)
        assert loaded.match(f_back[box_a_back[1]:box_a_back[3], box_a_back[0]:box_a_back[2]]) >= 0.72
    print("[PASS] 6. Re-ID record save/load round-trip verified")

    # 7. 3-tier adaptive cascade selection (works offline even without local .pt weights)
    det.available_tiers = lambda: {"scout_n320": True, "verifier_s416": True, "confirm_m640": True}  # type: ignore[method-assign]
    t_fast, _, sz_fast, r_fast = det.choose_tier(tracker_state="locked", last_conf=0.90)
    assert t_fast == "scout_n320" and sz_fast == 320 and r_fast == "fast_locked_track"
    t_low, _, sz_low, r_low = det.choose_tier(tracker_state="locked", last_conf=0.40)
    assert t_low == "verifier_s416" and sz_low == 416 and r_low == "low_confidence"
    t_coast, _, _, r_coast = det.choose_tier(tracker_state="coasting", last_conf=0.90)
    assert t_coast == "verifier_s416" and r_coast == "coasting_relock"
    t_hold, _, sz_hold, r_hold = det.choose_tier(tracker_state="holding", last_conf=0.90)
    assert t_hold == "confirm_m640" and sz_hold == 640 and r_hold == "out_of_frame_recovery"
    t_stat, _, _, r_stat = det.choose_tier(tracker_state="locked", last_conf=0.90, stationary=True)
    assert t_stat == "confirm_m640" and r_stat == "stationary_confirm"
    det.frame_count = 20
    t_ref, _, _, r_ref = det.choose_tier(tracker_state="locked", last_conf=0.90)
    assert t_ref == "verifier_s416" and r_ref == "periodic_reid_refresh"
    print("[PASS] 7. 3-tier adaptive cascade (n@320 -> s@416 -> m@640) verified on all triggers")


if __name__ == "__main__":
    run_all()
