"""Non-destructive media helpers: bundles, case-insensitive image listing, checked image writes, stitching."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"})

try:
    import cv2 as _cv2
    import numpy as _np
except ImportError:  # optional vision extra
    _cv2 = None
    _np = None


def timestamp_slug() -> str:
    return datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")


def safe_slug(text: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip().lower())
    return cleaned.strip("_") or "item"


def create_bundle(unsorted_root: Path, prefix: str, metadata: dict[str, Any] | None = None) -> Path:
    base = f"{safe_slug(prefix)}_{timestamp_slug()}"
    bundle = unsorted_root / base
    counter = 1
    while bundle.exists():
        bundle = unsorted_root / f"{base}_{counter}"
        counter += 1
    bundle.mkdir(parents=True, exist_ok=True)
    if metadata is not None:
        write_metadata(bundle, metadata)
    return bundle


def write_metadata(bundle: Path, metadata: dict[str, Any]) -> Path:
    meta_path = bundle / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return meta_path


def list_images(
    root: Path,
    *,
    recursive: bool = False,
    exclude_dirs: frozenset[str] = frozenset(),
) -> list[Path]:
    """Case-insensitive image listing (.jpg/.jpeg/.png/.tif/.tiff/.bmp), sorted for stable ordering."""
    if not root.exists():
        return []
    it = root.rglob("*") if recursive else root.glob("*")
    excluded = {d.lower() for d in exclude_dirs}
    out: list[Path] = []
    for p in it:
        if not p.is_file() or p.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if excluded:
            rel_parts = {part.lower() for part in p.relative_to(root).parts[:-1]}
            if rel_parts & excluded:
                continue
        out.append(p)
    return sorted(out)


def read_image(path: Path | str) -> Any | None:
    """Read an image safely (supports Unicode/non-ASCII paths on Windows). Returns ndarray or None."""
    if _cv2 is None or _np is None:
        return None
    p = Path(path)
    try:
        raw = p.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    arr = _np.frombuffer(raw, dtype=_np.uint8)
    try:
        return _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    except _cv2.error:
        return None


def write_image(path: Path, img: Any, *, jpeg_quality: int = 94) -> str | None:
    """Write an image safely (supports Unicode/non-ASCII paths on Windows). Returns error string or None."""
    if _cv2 is None:
        return "opencv-python is required to write images."
    ext = path.suffix.lower()
    if ext not in IMAGE_SUFFIXES:
        return f"Unsupported image extension: {path.suffix!r}"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return f"Cannot create output folder {path.parent}: {exc}"
    params = [_cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)] if ext in (".jpg", ".jpeg") else []
    try:
        ok_enc, buf = _cv2.imencode(ext, img, params)
    except _cv2.error as exc:
        return f"OpenCV could not encode {path.name}: {exc}"
    if not ok_enc:
        return f"OpenCV could not encode {path.name}"
    try:
        path.write_bytes(buf.tobytes())
    except OSError as exc:
        return f"Failed to write image to {path}: {exc}"
    return None


def _to_bgr(img: Any) -> Any:
    if img.ndim == 2:
        return _cv2.cvtColor(img, _cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return _cv2.cvtColor(img, _cv2.COLOR_BGRA2BGR)
    return img


def stitch_panels_to_width(panels: list[Any], target_width: int = 7680) -> tuple[Any, str]:
    """Stitch panels with OpenCV's panorama stitcher (clean horizontal fallback), optionally resizing."""
    if _cv2 is None or _np is None:
        raise RuntimeError("opencv-python is required for stitching.")
    bgr = [_to_bgr(p) for p in panels]
    stitcher = _cv2.Stitcher_create(_cv2.Stitcher_PANORAMA)
    try:
        status, pano = stitcher.stitch(bgr)
    except _cv2.error:
        status, pano = -1, None
    method = "cv2_stitcher"
    if status != _cv2.STITCHER_OK or pano is None or pano.size == 0:
        min_h = max(1, min(p.shape[0] for p in bgr))
        resized = [_cv2.resize(p, (max(1, round(p.shape[1] * (min_h / max(1, p.shape[0])))), min_h)) for p in bgr]
        pano = _np.hstack(resized)
        method = "horizontal_fallback"
    ph, pw = pano.shape[:2]
    if target_width > 0 and pw != target_width:
        scale = target_width / float(max(1, pw))
        pano = _cv2.resize(pano, (target_width, max(1, round(ph * scale))), interpolation=_cv2.INTER_CUBIC)
    return pano, method
