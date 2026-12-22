"""Optional lightweight plugin loader for future integrations (Siril, Discord, Home Assistant)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


def load_plugins(plugins_dir: Path, mcp: Any, ctx: Any) -> list[str]:
    """Load any ``*.py`` plugin exposing ``register_plugin(mcp, ctx)`` (skips broken plugins cleanly)."""
    loaded: list[str] = []
    if not plugins_dir.exists():
        return loaded
    for path in sorted(plugins_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"seestar_v2_plugin_{path.stem}", path)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "register_plugin", None)
            if callable(fn):
                fn(mcp, ctx)
                loaded.append(path.stem)
        except Exception as exc:
            events = getattr(ctx, "events", None)
            if events is not None:
                events.publish("plugin_load_error", {"plugin": path.stem, "error": f"{type(exc).__name__}: {exc}"})
    return loaded
