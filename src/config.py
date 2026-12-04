"""Configuration loader for SemanticNewsRec."""

from pathlib import Path
from typing import Any, Dict

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration and resolve relative paths against project root."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve path fields relative to project root
    cfg["project_root"] = str(PROJECT_ROOT)
    for section, keys in [
        ("data", ["raw_dir", "processed_dir"]),
        ("evaluation", ["reports_dir", "figures_dir"]),
    ]:
        for key in keys:
            rel = Path(cfg[section][key])
            if not rel.is_absolute():
                cfg[section][key] = str(PROJECT_ROOT / rel)
    return cfg
