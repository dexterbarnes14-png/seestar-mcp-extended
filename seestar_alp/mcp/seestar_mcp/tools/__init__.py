"""MCP tool modules. Each module defines ``register(mcp)``; add new modules to ``register_all``."""

from importlib import import_module
from typing import Any

_MODULES = (
    "state",
    "pointing",
    "imaging",
    "settings",
    "scheduling",
    "system",
    "focus",
    "filter_wheel",
    "movement",
    "video",
    "tracking",
    "media",
    "environment",
    "orchestrator",
    "library",
    "meteors",
    "comets",
    "mega_photo",
    "vision_assist",
    "sky_extras",
    "milky_way",
    "pro_features",
    "active_track",
    "plane_intercept",
    "garden_spotters",
)


def register_all(mcp: Any) -> None:
    # Imported lazily so tool modules can import ``seestar_mcp.server`` without a cycle.
    for name in _MODULES:
        import_module(f"{__name__}.{name}").register(mcp)
