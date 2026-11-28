"""Configuration loading and project paths."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

# When packaged with PyInstaller, bundled resources live in sys._MEIPASS.
PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"

OULAD_TABLES = (
    "courses",
    "assessments",
    "vle",
    "studentInfo",
    "studentRegistration",
    "studentAssessment",
    "studentVle",
)


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML experiment configuration."""
    path = Path(path) if path else DEFAULT_CONFIG
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_path"] = str(path)
    return cfg


def resolve_path(cfg: dict, key: str) -> Path:
    """Resolve a path from cfg['paths'] relative to the project root."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p


def config_hash(cfg: dict) -> str:
    """Short, stable hash of the configuration (for provenance)."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    blob = json.dumps(clean, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def activity_map(cfg: dict) -> dict[str, str]:
    """Map raw OULAD activity_type -> grouped activity name."""
    mapping: dict[str, str] = {}
    for group, types in cfg["activity_groups"].items():
        for t in types:
            mapping[t] = group
    return mapping


def activity_groups(cfg: dict) -> list[str]:
    return list(cfg["activity_groups"].keys())
