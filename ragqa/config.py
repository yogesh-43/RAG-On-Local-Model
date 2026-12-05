"""Load config.yaml. Relative paths in it are resolved against the project root."""

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path = ROOT / "config.yaml") -> dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {key: ROOT / value for key, value in cfg["paths"].items()}
    return cfg
