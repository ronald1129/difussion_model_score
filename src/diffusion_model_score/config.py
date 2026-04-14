from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    root = path.resolve().parent.parent
    paths = config.setdefault("paths", {})
    for key, value in list(paths.items()):
        if value is None:
            continue
        candidate = Path(value)
        if not candidate.is_absolute():
            paths[key] = str((root / candidate).resolve())
    return config

