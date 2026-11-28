"""Component (i): loading and validating the OULAD tables.

OULAD (Kuzilek, Hlosta and Zdrahal, 2017) consists of seven CSV files.
The largest, studentVle.csv (>10 million rows), is read in chunks and
immediately reduced to *daily totals per grouped activity*, which is all
the downstream pipeline needs. This keeps memory use laptop-friendly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import OULAD_TABLES, activity_map
from .utils import get_logger

log = get_logger("pathways.data")

NA_VALUES = ["?", ""]

SCHEMA: dict[str, dict[str, str]] = {
    "courses": {
        "code_module": "str", "code_presentation": "str",
        "module_presentation_length": "float",
    },
    "assessments": {
        "code_module": "str", "code_presentation": "str",
        "id_assessment": "int", "assessment_type": "str",
        "date": "float", "weight": "float",
    },
    "vle": {
        "id_site": "int", "code_module": "str", "code_presentation": "str",
        "activity_type": "str", "week_from": "float", "week_to": "float",
    },
    "studentInfo": {
        "code_module": "str", "code_presentation": "str", "id_student": "int",
        "gender": "str", "region": "str", "highest_education": "str",
        "imd_band": "str", "age_band": "str", "num_of_prev_attempts": "float",
        "studied_credits": "float", "disability": "str", "final_result": "str",
    },
    "studentRegistration": {
        "code_module": "str", "code_presentation": "str", "id_student": "int",
        "date_registration": "float", "date_unregistration": "float",
    },
    "studentAssessment": {
        "id_assessment": "int", "id_student": "int", "date_submitted": "float",
        "is_banked": "float", "score": "float",
    },
    "studentVle": {
        "code_module": "str", "code_presentation": "str", "id_student": "int",
        "id_site": "int", "date": "float", "sum_click": "float",
    },
}


@dataclass
class OuladData:
    """Container for the loaded (small) tables plus aggregated activity."""
    courses: pd.DataFrame
    assessments: pd.DataFrame
    vle: pd.DataFrame
    student_info: pd.DataFrame
    registration: pd.DataFrame
    student_assessment: pd.DataFrame
    daily: pd.DataFrame                       # aggregated studentVle
    validation: pd.DataFrame = field(default_factory=pd.DataFrame)


def raw_files_status(raw_dir: Path) -> dict[str, bool]:
    return {t: (Path(raw_dir) / f"{t}.csv").exists() for t in OULAD_TABLES}


def _coerce(df: pd.DataFrame, table: str) -> pd.DataFrame:
    for col, kind in SCHEMA[table].items():
        if col not in df.columns:
            continue
        if kind == "str":
            df[col] = df[col].astype("string").str.strip().astype(object)
        elif kind == "int":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    return df


def read_table(raw_dir: Path, table: str) -> pd.DataFrame:
    path = Path(raw_dir) / f"{table}.csv"
    df = pd.read_csv(path, na_values=NA_VALUES, keep_default_na=True,
                     low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    return _coerce(df, table)


class _Report:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, table: str, check: str, status: str, detail: str) -> None:
        self.rows.append({"table": table, "check": check,
                          "status": status, "detail": detail})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["table", "check", "status", "detail"])


def _check_columns(df: pd.DataFrame, table: str, rep: _Report) -> None:
    missing = [c for c in SCHEMA[table] if c not in df.columns]
    if missing:
        rep.add(table, "required columns", "FAIL", f"missing: {missing}")
        raise ValueError(f"{table}.csv is missing columns {missing}")
    rep.add(table, "required columns", "PASS",
            f"{len(SCHEMA[table])} columns present")


def _check_missing(df: pd.DataFrame, table: str, rep: _Report,
                   allowed: tuple[str, ...] = ()) -> None:
    rate = df.isna().mean()
    bad = {c: round(float(r) * 100, 2) for c, r in rate.items()
           if r > 0 and c not in allowed}
    ok = {c: round(float(r) * 100, 2) for c, r in rate.items()
          if r > 0 and c in allowed}
    if bad:
        rep.add(table, "missing values", "WARN", f"% missing: {bad}")
    else:
        rep.add(table, "missing values", "PASS",
                "no unexpected missing values" + (f"; expected gaps {ok}" if ok else ""))


def validate_small_tables(t: dict[str, pd.DataFrame], rep: _Report) -> None:
    for name, df in t.items():
        _check_columns(df, name, rep)
        rep.add(name, "row count", "PASS" if len(df) else "FAIL", f"{len(df):,} rows")

    _check_missing(t["courses"], "courses", rep)
    _check_missing(t["assessments"], "assessments", rep, ("date",))
    _check_missing(t["vle"], "vle", rep, ("week_from", "week_to"))
    _check_missing(t["studentInfo"], "studentInfo", rep, ("imd_band",))
    _check_missing(t["studentRegistration"], "studentRegistration", rep,
                   ("date_registration", "date_unregistration"))
    _check_missing(t["studentAssessment"], "studentAssessment", rep,
                   ("score", "date_submitted"))

    si = t["studentInfo"]
    keys = ["code_module", "code_presentation", "id_student"]
    dup = int(si.duplicated(keys).sum())
    rep.add("studentInfo", "unique enrolments", "PASS" if dup == 0 else "WARN",
            f"{dup} duplicate student-module-presentation rows")

    outcomes = set(si["final_result"].dropna().unique())
    expected = {"Pass", "Fail", "Withdrawn", "Distinction"}
    rep.add("studentInfo", "outcome labels",
            "PASS" if outcomes <= expected else "WARN",
            f"found {sorted(outcomes)}")

    reg = t["studentRegistration"]
    merged = si.merge(reg, on=keys, how="left", indicator=True)
    orphan = int((merged["_merge"] == "left_only").sum())
    rep.add("studentRegistration", "every enrolment registered",
            "PASS" if orphan == 0 else "WARN", f"{orphan} enrolments without registration")

    sa = t["studentAssessment"]
    unknown = int((~sa["id_assessment"].isin(t["assessments"]["id_assessment"])).sum())
    rep.add("studentAssessment", "assessment keys resolve",
            "PASS" if unknown == 0 else "WARN", f"{unknown} unknown assessment ids")

    vle = t["vle"]
    cov = float(vle["week_from"].notna().mean())
    rep.add("vle", "planned-week coverage", "INFO",
            f"{cov:.1%} of sites have a planned week_from (intended structure)")


def load_daily_activity(raw_dir: Path, vle: pd.DataFrame, cfg: dict,
                        modules: list[str] | None, rep: _Report) -> pd.DataFrame:
    """Stream studentVle.csv and aggregate to daily clicks per activity group."""
    amap = activity_map(cfg)
    site_type = vle.drop_duplicates("id_site").set_index("id_site")["activity_type"]
    site_group = site_type.map(lambda a: amap.get(a, "Other"))
    site_group.index = site_group.index.astype("int64")

    path = Path(raw_dir) / "studentVle.csv"
    keys = ["code_module", "code_presentation", "id_student", "date", "activity"]
    # fixed category lists so every chunk is stored compactly and chunks
    # can be combined without ever creating millions of text values
    mod_dt = pd.CategoricalDtype(sorted(vle["code_module"].dropna().astype(str).unique()))
    pres_dt = pd.CategoricalDtype(sorted(vle["code_presentation"].dropna().astype(str).unique()))
    act_dt = pd.CategoricalDtype(sorted(set(site_group.dropna().unique()) | {"Other"}))
    parts: list[pd.DataFrame] = []
    n_rows = n_unknown = n_bad = 0
    reader = pd.read_csv(
        path, chunksize=int(cfg["data"]["chunksize"]),
        dtype={"code_module": str, "code_presentation": str},
        na_values=NA_VALUES,
    )
    for i, chunk in enumerate(reader):
        chunk.columns = [c.strip() for c in chunk.columns]
        if i == 0:
            _check_columns(chunk, "studentVle", rep)
        n_rows += len(chunk)
        if modules:
            chunk = chunk[chunk["code_module"].isin(modules)]
        chunk = chunk.dropna(subset=["id_student", "id_site", "date", "sum_click"])
        bad = chunk["sum_click"] <= 0
        n_bad += int(bad.sum())
        chunk = chunk[~bad]
        grp = chunk["id_site"].astype("int64").map(site_group)
        n_unknown += int(grp.isna().sum())
        chunk = chunk.assign(activity=grp.fillna("Other").astype(act_dt))
        chunk["code_module"] = chunk["code_module"].astype(mod_dt)
        chunk["code_presentation"] = chunk["code_presentation"].astype(pres_dt)
        chunk["id_student"] = chunk["id_student"].astype("int64")
        chunk["date"] = chunk["date"].astype("int32")
        agg = (chunk.groupby(keys, sort=False, observed=True)["sum_click"].sum()
               .reset_index().rename(columns={"sum_click": "clicks"}))
        parts.append(agg)
        log.info("  studentVle chunk %d: %s rows read", i + 1, f"{n_rows:,}")

    daily = pd.concat(parts, ignore_index=True)
    del parts
    daily = daily.groupby(keys, sort=False, observed=True)["clicks"].sum().reset_index()
    daily["id_student"] = daily["id_student"].astype("int64")
    daily["date"] = daily["date"].astype("int32")
    daily["clicks"] = daily["clicks"].astype("int32")

    rep.add("studentVle", "row count", "PASS", f"{n_rows:,} raw interaction rows")
    rep.add("studentVle", "site keys resolve", "PASS" if n_unknown == 0 else "WARN",
            f"{n_unknown:,} rows with unknown id_site (grouped as 'Other')")
    rep.add("studentVle", "positive clicks", "PASS" if n_bad == 0 else "WARN",
            f"{n_bad:,} rows with non-positive sum_click removed")
    rep.add("studentVle", "daily aggregation", "INFO",
            f"reduced to {len(daily):,} learner-day-activity records")
    return daily


def load_oulad(raw_dir: Path, cfg: dict) -> OuladData:
    """Load, validate and reduce the seven OULAD tables."""
    raw_dir = Path(raw_dir)
    status = raw_files_status(raw_dir)
    missing = [t for t, ok in status.items() if not ok]
    if missing:
        raise FileNotFoundError(
            f"Missing data files in {raw_dir}: {[m + '.csv' for m in missing]}"
        )
    rep = _Report()
    small = {t: read_table(raw_dir, t) for t in OULAD_TABLES if t != "studentVle"}
    validate_small_tables(small, rep)

    modules = cfg["data"].get("modules") or None
    if modules:
        for name in ("courses", "assessments", "vle", "studentInfo", "studentRegistration"):
            small[name] = small[name][small[name]["code_module"].isin(modules)].copy()
        valid_ids = small["assessments"]["id_assessment"]
        small["studentAssessment"] = small["studentAssessment"][
            small["studentAssessment"]["id_assessment"].isin(valid_ids)].copy()
        rep.add("all", "module subset", "INFO", f"restricted to modules {modules}")

    daily = load_daily_activity(raw_dir, small["vle"], cfg, modules, rep)
    return OuladData(
        courses=small["courses"], assessments=small["assessments"], vle=small["vle"],
        student_info=small["studentInfo"], registration=small["studentRegistration"],
        student_assessment=small["studentAssessment"], daily=daily,
        validation=rep.frame(),
    )


def presentation_start(code_presentation: str) -> pd.Timestamp:
    """Approximate calendar start: 'B' presentations start in February,
    'J' presentations in October (Kuzilek, Hlosta and Zdrahal, 2017)."""
    year = int(str(code_presentation)[:4])
    month = 2 if str(code_presentation).upper().endswith("B") else 10
    return pd.Timestamp(year=year, month=month, day=1)


def presentation_year(code_presentation: pd.Series) -> pd.Series:
    return code_presentation.astype(str).str[:4].astype(int)


def make_case_id(module: pd.Series, presentation: pd.Series, student: pd.Series) -> pd.Series:
    return (module.astype(str) + "_" + presentation.astype(str) + "_"
            + student.astype("int64").astype(str))


def safe_int(x: float) -> int | None:
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else int(x)
