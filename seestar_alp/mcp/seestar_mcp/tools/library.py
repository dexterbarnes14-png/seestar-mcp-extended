"""unsorted/ inbox staging, weekly AI-assisted library sorter, and searchable offline HTML gallery."""

from __future__ import annotations

import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from seestar_mcp._ext_common import (
    DEFAULT_MEDIA_DIR,
    load_state,
    save_state,
    timestamp_slug,
)

UNSORTED_DIR = DEFAULT_MEDIA_DIR / "unsorted"
UNDO_LOG_PATH = DEFAULT_MEDIA_DIR / ".sort_undo_log.json"


def _slug(text: str) -> str:
    clean = "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip())
    return clean.strip("_") or "general"


def resolve_unsorted_bundle(name: str = "capture") -> Path:
    """Create and return a self-contained bundle folder inside Seestar_MCP/unsorted/."""
    bundle = UNSORTED_DIR / f"{timestamp_slug()}_{_slug(name)}"
    bundle.mkdir(parents=True, exist_ok=True)
    return bundle


def _propose_destination(meta: dict[str, Any], folder_name: str) -> str:
    location = _slug(str(meta.get("location_label") or load_state().get("location_label") or "default"))
    category = _slug(str(meta.get("category") or "space")).lower()
    sub = str(meta.get("subcategory") or "").strip().strip("/")
    target = _slug(str(meta.get("target") or folder_name))
    date_str = str(meta.get("date") or datetime.now(timezone.utc).strftime("%Y-%m-%d"))

    parts = [location, category]
    if sub:
        parts.extend(_slug(p) for p in sub.split("/") if p.strip())
    parts.append(target)
    parts.append(date_str)
    return "/".join(parts)


async def set_location_label_tool(label: str) -> dict[str, Any]:
    """Set the active location folder label (e.g., 'home', 'dark_site', 'backyard')."""
    slug = _slug(label).lower()
    state = load_state()
    state["location_label"] = slug
    save_state(state)
    return {"ok": True, "location_label": slug}


async def get_unsorted_path_tool(name: str = "capture") -> dict[str, Any]:
    """Create and return a new bundle folder inside Seestar_MCP/unsorted/ for safe live capture."""
    bundle = resolve_unsorted_bundle(name)
    (bundle / "raw").mkdir(exist_ok=True)
    return {
        "ok": True,
        "bundle_dir": str(bundle),
        "raw_dir": str(bundle / "raw"),
        "location_label": load_state().get("location_label", "default"),
    }


async def review_unsorted_tool() -> dict[str, Any]:
    """Inspect all bundles waiting in Seestar_MCP/unsorted/ with metadata and proposed destinations."""
    UNSORTED_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for entry in sorted(UNSORTED_DIR.iterdir()):
        if not entry.is_dir():
            continue
        meta_path = entry / "metadata.json"
        meta: dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                meta = {}
        manifest_path = entry / "manifest.json"
        in_progress = False
        if manifest_path.exists():
            try:
                mf = json.loads(manifest_path.read_text(encoding="utf-8"))
                in_progress = str(mf.get("status", "")).lower() == "in_progress"
            except (OSError, json.JSONDecodeError):
                pass
        status = str(meta.get("status", "")).lower()
        if status == "in_progress":
            in_progress = True

        proposed = _propose_destination(meta, entry.name)
        items.append(
            {
                "bundle_name": entry.name,
                "bundle_path": str(entry),
                "in_progress": in_progress,
                "metadata": meta,
                "proposed_dest": str(DEFAULT_MEDIA_DIR / proposed),
                "file_count": sum(1 for p in entry.rglob("*") if p.is_file()),
            }
        )
    return {"ok": True, "unsorted_dir": str(UNSORTED_DIR), "count": len(items), "items": items}


async def sort_unsorted_library_tool(
    dry_run: bool = True,
    moves: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Move completed bundles from unsorted/ into <location>/<category>/... (atomic whole-bundle move + undo log).

    Skips any bundle marked status='in_progress'. Pass dry_run=false to actually move files
    and rebuild the searchable HTML gallery.
    """
    review = await review_unsorted_tool()
    override_map = {m["bundle_name"]: m["dest_rel"] for m in (moves or []) if "bundle_name" in m and "dest_rel" in m}
    plan: list[dict[str, Any]] = []
    skipped: list[str] = []

    for item in review["items"]:
        if item["in_progress"]:
            skipped.append(item["bundle_name"])
            continue
        src = Path(item["bundle_path"])
        dest = (
            DEFAULT_MEDIA_DIR / override_map[item["bundle_name"]]
            if item["bundle_name"] in override_map
            else Path(item["proposed_dest"])
        )
        if dest.exists():
            dest = dest.parent / f"{dest.name}_{timestamp_slug()}"
        plan.append({"bundle_name": item["bundle_name"], "src": str(src), "dest": str(dest)})

    if dry_run:
        return {"ok": True, "dry_run": True, "planned_moves": plan, "skipped_in_progress": skipped}

    done: list[dict[str, Any]] = []
    for mv in plan:
        src, dest = Path(mv["src"]), Path(mv["dest"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dest))
        done.append({**mv, "moved_utc": datetime.now(timezone.utc).isoformat()})

    # Persist undo log
    existing_log: list[dict[str, Any]] = []
    if UNDO_LOG_PATH.exists():
        try:
            existing_log = json.loads(UNDO_LOG_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_log = []
    existing_log.extend(done)
    UNDO_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    UNDO_LOG_PATH.write_text(json.dumps(existing_log, indent=2), encoding="utf-8")

    gallery = await build_gallery_html_tool()
    return {
        "ok": True,
        "dry_run": False,
        "moved_count": len(done),
        "moved": done,
        "skipped_in_progress": skipped,
        "gallery": gallery,
    }


def _find_preview_image(bundle_dir: Path) -> Path | None:
    for candidate in (
        "mega_photo_preview.jpg",
        "mega_photo.png",
        "final.png",
        "final.jpg",
        "hdr_final.png",
        "context_overlay.jpg",
        "stacked.png",
    ):
        p = bundle_dir / candidate
        if p.exists():
            return p
    for p in sorted(bundle_dir.rglob("*")):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            return p
    return None


async def build_gallery_html_tool(location: str = "") -> dict[str, Any]:
    """Scan all metadata.json bundles and build an offline searchable HTML gallery (index.html)."""
    root = DEFAULT_MEDIA_DIR / _slug(location) if location else DEFAULT_MEDIA_DIR
    root.mkdir(parents=True, exist_ok=True)

    cards: list[dict[str, Any]] = []
    for meta_path in sorted(DEFAULT_MEDIA_DIR.rglob("metadata.json")):
        bundle_dir = meta_path.parent
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if location and str(meta.get("location_label", "")).lower() != _slug(location).lower():
            continue
        thumb = _find_preview_image(bundle_dir)
        if thumb is None:
            continue
        rel_thumb = thumb.relative_to(DEFAULT_MEDIA_DIR).as_posix()
        ctx = bundle_dir / "context_overlay.jpg"
        ba = bundle_dir / "before_after.jpg"
        gif = bundle_dir / "progress.gif"
        cards.append(
            {
                "title": str(meta.get("target") or bundle_dir.name),
                "location": str(meta.get("location_label") or "unknown"),
                "category": str(meta.get("category") or "space"),
                "subcategory": str(meta.get("subcategory") or ""),
                "date": str(meta.get("date") or ""),
                "filter": str(meta.get("filter") or ""),
                "exposure": str(meta.get("exposure") or ""),
                "thumb": rel_thumb,
                "context": ctx.relative_to(DEFAULT_MEDIA_DIR).as_posix() if ctx.exists() else "",
                "before_after": ba.relative_to(DEFAULT_MEDIA_DIR).as_posix() if ba.exists() else "",
                "progress_gif": gif.relative_to(DEFAULT_MEDIA_DIR).as_posix() if gif.exists() else "",
            }
        )

    cards_json = json.dumps(cards)
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Seestar S30 Plus Library Gallery</title>
<style>
  body {{ font-family: system-ui, sans-serif; background:#0b0f17; color:#e6edf7; margin:0; padding:24px; }}
  h1 {{ margin:0 0 12px; font-size:1.5rem; }}
  .controls {{ display:flex; gap:10px; flex-wrap:wrap; margin-bottom:20px; }}
  input, select {{ background:#151c29; color:#e6edf7; border:1px solid #2b364d; padding:8px 12px; border-radius:6px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:16px; }}
  .card {{ background:#151c29; border:1px solid #243047; border-radius:10px; overflow:hidden; }}
  .card img {{ width:100%; height:190px; object-fit:cover; display:block; cursor:pointer; }}
  .meta {{ padding:10px 12px; font-size:0.86rem; line-height:1.4; }}
  .title {{ font-weight:700; font-size:0.98rem; margin-bottom:4px; }}
  .badges span {{ display:inline-block; background:#243047; padding:2px 7px; border-radius:4px; margin:2px 4px 0 0; font-size:0.75rem; }}
</style>
</head>
<body>
<h1>Seestar S30 Plus Gallery ({html.escape(str(len(cards)))} captures)</h1>
<div class="controls">
  <input id="q" placeholder="Search target, location, branch, filter..." oninput="render()">
  <select id="cat" onchange="render()">
    <option value="">All Categories</option>
    <option value="space">Space</option>
    <option value="planes">Planes</option>
    <option value="birds">Birds</option>
    <option value="wildlife">Wildlife</option>
    <option value="timelapses">Timelapses</option>
  </select>
</div>
<div id="grid" class="grid"></div>
<script>
const CARDS = {cards_json};
function render() {{
  const q = document.getElementById('q').value.toLowerCase();
  const cat = document.getElementById('cat').value.toLowerCase();
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  for (const c of CARDS) {{
    if (cat && c.category.toLowerCase() !== cat) continue;
    const hay = [c.title, c.location, c.category, c.subcategory, c.date, c.filter].join(' ').toLowerCase();
    if (q && !hay.includes(q)) continue;
    const div = document.createElement('div');
    div.className = 'card';
    div.innerHTML = `<img src="${{c.thumb}}" alt="${{c.title}}" onclick="window.open('${{c.thumb}}','_blank')">
      <div class="meta">
        <div class="title">${{c.title}}</div>
        <div>${{c.date}} · ${{c.location}}</div>
        <div class="badges">
          <span>${{c.category}}</span>
          ${{c.subcategory ? `<span>${{c.subcategory}}</span>` : ''}}
          ${{c.filter ? `<span>${{c.filter}}</span>` : ''}}
          ${{c.context ? `<span style="cursor:pointer" onclick="window.open('${{c.context}}','_blank')">Context Box</span>` : ''}}
          ${{c.before_after ? `<span style="cursor:pointer" onclick="window.open('${{c.before_after}}','_blank')">Before/After</span>` : ''}}
          ${{c.progress_gif ? `<span style="cursor:pointer" onclick="window.open('${{c.progress_gif}}','_blank')">Progress GIF</span>` : ''}}
        </div>
      </div>`;
    grid.appendChild(div);
  }}
}}
render();
</script>
</body>
</html>"""
    out_html = DEFAULT_MEDIA_DIR / "index.html"
    out_html.write_text(page, encoding="utf-8")
    return {"ok": True, "gallery_path": str(out_html), "card_count": len(cards)}


def register(mcp: Any) -> None:
    mcp.tool(name="set_location_label")(set_location_label_tool)
    mcp.tool(name="get_unsorted_path")(get_unsorted_path_tool)
    mcp.tool(name="review_unsorted")(review_unsorted_tool)
    mcp.tool(name="sort_unsorted_library")(sort_unsorted_library_tool)
    mcp.tool(name="build_gallery_html")(build_gallery_html_tool)
