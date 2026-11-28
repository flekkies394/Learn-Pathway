"""Find, check and import the seven data CSV files from a folder or a .zip file."""
from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

from pathways.config import OULAD_TABLES
from pathways.data_loader import SCHEMA

from .paths import imports_dir


@dataclass
class FileCheck:
    table: str
    path: Path | None
    size_mb: float
    status: str          # "OK", "Missing", "Wrong columns"
    detail: str


def _find_files(root: Path) -> dict[str, Path]:
    """Case-insensitive recursive search for the seven OULAD files."""
    found: dict[str, Path] = {}
    wanted = {f"{t.lower()}.csv": t for t in OULAD_TABLES}
    for p in root.rglob("*"):
        if p.is_file() and p.name.lower() in wanted:
            t = wanted[p.name.lower()]
            found.setdefault(t, p)
    return found


def _header(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        line = fh.readline()
    return [c.strip().strip('"') for c in line.strip().split(",")]


def check_source(source: Path) -> tuple[list[FileCheck], Path | None]:
    """Inspect a folder or .zip. Returns per-file checks and, if all seven
    files are usable, the single folder the pipeline should read from."""
    source = Path(source)
    if source.is_file() and source.suffix.lower() == ".zip":
        target = imports_dir() / source.stem
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        with zipfile.ZipFile(source) as z:
            for member in z.namelist():
                if member.lower().endswith(".csv"):
                    z.extract(member, target)
        source = target
    found = _find_files(source) if source.is_dir() else {}

    checks: list[FileCheck] = []
    for t in OULAD_TABLES:
        p = found.get(t)
        if p is None:
            checks.append(FileCheck(t, None, 0.0, "Missing", f"{t}.csv not found"))
            continue
        cols = _header(p)
        missing = [c for c in SCHEMA[t] if c not in cols]
        size = p.stat().st_size / 1e6
        if missing:
            checks.append(FileCheck(t, p, size, "Wrong columns", f"missing {missing}"))
        else:
            checks.append(FileCheck(t, p, size, "OK", f"{len(cols)} columns"))

    if all(c.status == "OK" for c in checks):
        folders = {c.path.parent for c in checks}
        if len(folders) == 1:
            return checks, folders.pop()
        # files spread over several folders: copy them together
        target = imports_dir() / "combined"
        target.mkdir(parents=True, exist_ok=True)
        for c in checks:
            shutil.copy2(c.path, target / f"{c.table}.csv")
        return checks, target
    return checks, None
