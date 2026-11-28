"""Logging, timing and persistence helpers."""
from __future__ import annotations

import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "pathways") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FMT, "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


@contextmanager
def timed(step: str, logger: logging.Logger, timings: dict | None = None):
    start = time.perf_counter()
    logger.info("> %s ...", step)
    yield
    elapsed = time.perf_counter() - start
    logger.info("  %s finished in %.1fs", step, elapsed)
    if timings is not None:
        timings[step] = round(elapsed, 2)


def parquet_available() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def save_table(df: pd.DataFrame, path: Path) -> Path:
    """Save a table as Parquet when pyarrow exists, otherwise gzip CSV.

    `path` is given without extension.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".parquet", ".csv.gz"):
        old = path.with_name(path.name + ext)
        if old.exists():
            old.unlink()
    df = df.copy()
    for col in df.columns:
        if isinstance(df[col].dtype, pd.CategoricalDtype):
            df[col] = df[col].astype(str)
    if parquet_available():
        out = path.with_name(path.name + ".parquet")
        df.to_parquet(out, index=False)
    else:
        out = path.with_name(path.name + ".csv.gz")
        df.to_csv(out, index=False, compression="gzip")
    return out


def load_table(path: Path) -> pd.DataFrame:
    path = Path(path)
    pq = path.with_name(path.name + ".parquet")
    csv = path.with_name(path.name + ".csv.gz")
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        df = pd.read_csv(csv)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    raise FileNotFoundError(f"No table found at {path}(.parquet|.csv.gz)")


def table_exists(path: Path) -> bool:
    path = Path(path)
    return (path.with_name(path.name + ".parquet").exists()
            or path.with_name(path.name + ".csv.gz").exists())


class _NpEncoder(json.JSONEncoder):
    def default(self, o: Any):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return o.isoformat()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def save_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, cls=_NpEncoder)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_pickle(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)


def load_pickle(path: Path) -> Any:
    return joblib.load(path)
