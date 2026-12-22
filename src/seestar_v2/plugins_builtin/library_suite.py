"""Built-in v2 plugin (Batch 4a): non-destructive library sorter, gallery builder & showcase helpers."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any

from seestar_v2.context import AppContext
from seestar_v2.core import list_images, read_image, safe_slug, write_image
from seestar_v2.safety import ErrorCode, err, ok

try:
    import cv2 as _cv2
    import numpy as _np
except ImportError:
    _cv2 = None
    _np = None


def register_plugin(mcp: Any, ctx: AppContext) -> None:
    """Register Batch 4a library management & showcase tools."""

    @mcp.tool()
    def library(
        action: str = "review",
        before_path: str = "",
        after_path: str = "",
        output_path: str = "",
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Library suite: action='review' | 'sort' | 'gallery_html' | 'before_after' | 'daily_showcase'."""
        a = action.strip().lower()
        unsorted = ctx.settings.unsorted_dir
        unsorted.mkdir(parents=True, exist_ok=True)

        if a == "review":
            bundles = []
            for d in sorted(unsorted.iterdir()):
                if not d.is_dir():
                    continue
                meta_p = d / "metadata.json"
                meta: dict[str, Any] = {}
                meta_err: str | None = None
                if meta_p.exists():
                    try:
                        parsed = json.loads(meta_p.read_text(encoding="utf-8"))
                        meta = parsed if isinstance(parsed, dict) else {}
                    except (OSError, json.JSONDecodeError) as exc:
                        meta_err = str(exc)
                entry: dict[str, Any] = {"name": d.name, "path": str(d), "metadata": meta}
                if meta_err:
                    entry["metadata_error"] = meta_err
                bundles.append(entry)
            return ok(count=len(bundles), bundles=bundles)

        if a == "sort":
            moved: list[dict[str, str]] = []
            for d in sorted(unsorted.iterdir()):
                if not d.is_dir():
                    continue
                meta_p = d / "metadata.json"
                meta: dict[str, Any] = {}
                if meta_p.exists():
                    try:
                        parsed = json.loads(meta_p.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            meta = parsed
                    except (OSError, json.JSONDecodeError):
                        meta = {}
                loc = safe_slug(str(meta.get("location_label") or ctx.state.load().get("location_label") or "default"))
                cat = safe_slug(str(meta.get("category") or "misc"))
                base_dest = ctx.settings.media_dir / loc / cat / d.name
                dest = base_dest
                counter = 1
                while dest.exists():
                    dest = base_dest.with_name(f"{base_dest.name}_{counter}")
                    counter += 1
                if not dry_run:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(d), str(dest))
                moved.append({"from": str(d), "to": str(dest)})
            return ok(action="sort", dry_run=dry_run, count=len(moved), moved=moved)

        if a == "gallery_html":
            imgs = list_images(ctx.settings.media_dir, recursive=True, exclude_dirs=frozenset({"rejected"}))
            shown_imgs = imgs[:100]
            truncated = len(imgs) > len(shown_imgs)
            heading = f"Seestar Gallery ({len(shown_imgs)} of {len(imgs)})" if truncated else f"Seestar Gallery ({len(imgs)})"
            cards = "\n".join(
                f'<div class="card"><img src="{html.escape(p.as_uri())}" loading="lazy"><div class="cap">{html.escape(p.name)}</div></div>'
                for p in shown_imgs
            )
            page = (
                "<!doctype html><html><head><meta charset='utf-8'><title>Seestar Gallery</title>"
                "<style>body{font-family:system-ui;background:#dce3ec;color:#111;margin:24px}"
                ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px}"
                ".card{background:#fff;border-radius:12px;overflow:hidden;box-shadow:0 2px 8px rgba(0,0,0,.06)}"
                "img{width:100%;height:160px;object-fit:cover;display:block}.cap{padding:8px;font-size:12px}</style>"
                f"</head><body><h2>{heading}</h2><div class='grid'>{cards}</div></body></html>"
            )
            dest = Path(output_path) if output_path else ctx.settings.media_dir / "gallery.html"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(page, encoding="utf-8")
            return ok(
                action="gallery_html",
                images=len(imgs),
                shown=len(shown_imgs),
                truncated=truncated,
                output_path=str(dest),
            )

        if a == "before_after":
            if _cv2 is None or _np is None:
                return err(ErrorCode.DEPENDENCY_MISSING, "opencv-python is required for before_after.")
            if not before_path or not after_path:
                return err(ErrorCode.INVALID_INPUT, "before_path and after_path are required.")
            im1, im2 = read_image(before_path), read_image(after_path)
            if im1 is None or im2 is None:
                return err(ErrorCode.NOT_FOUND, "Could not read before_path or after_path.")
            if im1.ndim == 2:
                im1 = _cv2.cvtColor(im1, _cv2.COLOR_GRAY2BGR)
            elif im1.ndim == 3 and im1.shape[2] == 4:
                im1 = _cv2.cvtColor(im1, _cv2.COLOR_BGRA2BGR)
            if im2.ndim == 2:
                im2 = _cv2.cvtColor(im2, _cv2.COLOR_GRAY2BGR)
            elif im2.ndim == 3 and im2.shape[2] == 4:
                im2 = _cv2.cvtColor(im2, _cv2.COLOR_BGRA2BGR)
            h = max(1, min(im1.shape[0], im2.shape[0]))
            w1 = max(1, round(im1.shape[1] * (h / max(1, im1.shape[0]))))
            w2 = max(1, round(im2.shape[1] * (h / max(1, im2.shape[0]))))
            r1 = _cv2.resize(im1, (w1, h))
            r2 = _cv2.resize(im2, (w2, h))
            combo = _np.hstack([r1, r2])
            dest = Path(output_path) if output_path else Path(after_path).with_name("before_after.jpg")
            werr = write_image(dest, combo, jpeg_quality=94)
            if werr:
                return err(ErrorCode.DEVICE_ERROR, werr)
            return ok(action="before_after", output_path=str(dest))

        if a == "daily_showcase":
            imgs = list_images(ctx.settings.media_dir, recursive=True, exclude_dirs=frozenset({"rejected"}))
            return ok(action="daily_showcase", total_images=len(imgs), latest=[str(p) for p in imgs[-5:]])

        return err(ErrorCode.INVALID_INPUT, f"Unknown library action {action!r}.")
