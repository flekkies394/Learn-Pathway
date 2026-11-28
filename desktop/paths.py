"""Where the desktop application keeps its files.

Results, evaluation responses and contact records are stored per user in
%LOCALAPPDATA%\\Learn-Pathway on Windows (or ~/.learn-pathway elsewhere), so the
program can be installed in Program Files without needing write access there.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def resource_root() -> Path:
    """Folder containing bundled resources (config, icon)."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def user_root() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    root = Path(base) / "Learn-Pathway" if base else Path.home() / ".learn-pathway"
    root.mkdir(parents=True, exist_ok=True)
    return root


def artifacts_dir() -> Path:
    return user_root() / "results"


def imports_dir() -> Path:
    return user_root() / "imported_data"


def synthetic_dir() -> Path:
    return user_root() / "demo_data"


def log_file() -> Path:
    return user_root() / "learn-pathway.log"


def icon_path() -> Path:
    return resource_root() / "desktop" / "assets" / "learn-pathway.ico"
