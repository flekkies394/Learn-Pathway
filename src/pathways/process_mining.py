"""Component (iii): process discovery, variant analysis and conformance (RQ1).

Two layers are provided:

* Fast, vectorised pandas implementations of directly-follows graphs (DFG),
  variants, motifs and DFG-based conformance. These scale to the full OULAD
  event log and are used for the per-learner features in RQ3.
* PM4Py (Berti, van Zelst and van der Aalst, 2019) for the Inductive Miner
  (infrequent variant, Leemans, Fahland and van der Aalst, 2013) and
  token-based replay fitness/precision. PM4Py runs on a seeded sample of
  learners per outcome group to keep run time reasonable. If PM4Py is not
  installed or fails, the pipeline logs a warning and continues with the
  DFG-based measures, so a run never breaks.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger("pathways.process")

START, END = "Start", "End"


# --------------------------------------------------------------------------
# Directly-follows relations
# --------------------------------------------------------------------------
def _pairs(events: pd.DataFrame, include_start_end: bool = True) -> pd.DataFrame:
    """All directly-follows pairs (case_id, source, target), in order."""
    ev = events.sort_values(["case_id", "timestamp"], kind="mergesort")
    cid = ev["case_id"].to_numpy()
    act = ev["activity"].astype(str).to_numpy()
    same = np.empty(len(cid), dtype=bool)
    if len(cid):
        same[:-1] = cid[1:] == cid[:-1]
        same[-1] = False
    pairs = pd.DataFrame({"case_id": cid[:-1][same[:-1]] if len(cid) else [],
                          "source": act[:-1][same[:-1]] if len(cid) else [],
                          "target": act[1:][same[:-1]] if len(cid) else []})
    if include_start_end and len(cid):
        first = np.ones(len(cid), dtype=bool)
        first[1:] = cid[1:] != cid[:-1]
        last = ~same
        starts = pd.DataFrame({"case_id": cid[first], "source": START, "target": act[first]})
        ends = pd.DataFrame({"case_id": cid[last], "source": act[last], "target": END})
        pairs = pd.concat([starts, pairs, ends], ignore_index=True)
    return pairs


def directly_follows(events: pd.DataFrame, include_start_end: bool = True) -> pd.DataFrame:
    """DFG with edge frequency and number/share of learners using each edge."""
    pairs = _pairs(events, include_start_end)
    n_cases = events["case_id"].nunique()
    if pairs.empty:
        return pd.DataFrame(columns=["source", "target", "count", "cases", "case_share"])
    g = pairs.groupby(["source", "target"], observed=True)
    out = g.size().rename("count").to_frame()
    out["cases"] = g["case_id"].nunique()
    out = out.reset_index()
    out["case_share"] = out["cases"] / max(n_cases, 1)
    return out.sort_values("count", ascending=False).reset_index(drop=True)


def activity_profile(events: pd.DataFrame) -> pd.DataFrame:
    n = events["case_id"].nunique()
    g = events.groupby("activity", observed=True)
    out = pd.DataFrame({
        "events": g.size(),
        "learners": g["case_id"].nunique(),
    })
    out["events_per_learner"] = out["events"] / max(n, 1)
    out["share_learners"] = out["learners"] / max(n, 1)
    return out.reset_index()


def reference_edges(events: pd.DataFrame, min_support: float) -> set[tuple[str, str]]:
    """Edges used by at least `min_support` share of the reference learners."""
    dfg = directly_follows(events)
    keep = dfg[dfg["case_share"] >= min_support]
    return set(zip(keep["source"], keep["target"]))


def dfg_fitness(events: pd.DataFrame, ref: set[tuple[str, str]],
                allow_self_loops: bool = False) -> pd.Series:
    """Share of each learner's directly-follows steps that exist in `ref`.

    A lightweight conformance measure: 1.0 means every transition the
    learner made also appears in the reference (e.g. successful) pathway.
    """
    pairs = _pairs(events, include_start_end=True)
    pairs = pairs[pairs["target"] != END]
    if pairs.empty:
        return pd.Series(dtype=float)
    key = pd.Series(list(zip(pairs["source"], pairs["target"])), index=pairs.index)
    ok = key.isin(ref)
    if allow_self_loops:
        ok |= pairs["source"] == pairs["target"]
    return ok.groupby(pairs["case_id"], observed=True).mean()


def edge_distribution(events: pd.DataFrame) -> dict[tuple[str, str], float]:
    """Relative frequency of each directly-follows edge (pooled over learners)."""
    pairs = _pairs(events, include_start_end=True)
    pairs = pairs[pairs["target"] != END]
    if pairs.empty:
        return {}
    c = pairs.groupby(["source", "target"], observed=True).size()
    c = c / c.sum()
    return dict(zip(c.index, c.to_numpy()))


def stochastic_conformance(events: pd.DataFrame, ref_dist: dict) -> pd.Series:
    """1 - total-variation distance between each learner's edge-frequency
    distribution and the reference distribution (a simple stochastic
    conformance measure in the spirit of Leemans et al., 2019). 1.0 means
    the learner moves between activities in the same proportions as the
    reference learners."""
    pairs = _pairs(events, include_start_end=True)
    pairs = pairs[pairs["target"] != END]
    if pairs.empty:
        return pd.Series(dtype=float)
    c = pairs.groupby(["case_id", "source", "target"], observed=True).size().rename("n").reset_index()
    c["p"] = c["n"] / c.groupby("case_id", observed=True)["n"].transform("sum")
    key = pd.Series(list(zip(c["source"], c["target"])), index=c.index)
    c["q"] = key.map(ref_dist).fillna(0.0)
    c["absdiff"] = (c["p"] - c["q"]).abs()
    g = c.groupby("case_id", observed=True)
    tv = 0.5 * (g["absdiff"].sum() + (1.0 - g["q"].sum()).clip(lower=0))
    return 1.0 - tv


def transition_log_odds(events: pd.DataFrame, labels: pd.Series,
                        alpha: float = 1.0) -> dict[tuple[str, str], float]:
    """Laplace-smoothed log-odds of each transition being made by a
    successful (label 0) rather than unsuccessful (label 1) learner."""
    pairs = _pairs(events, include_start_end=True)
    pairs = pairs[pairs["target"] != END]
    pairs["label"] = pairs["case_id"].map(labels)
    pairs = pairs.dropna(subset=["label"])
    counts = pairs.groupby(["source", "target", "label"], observed=True).size().unstack(fill_value=0)
    for c in (0, 1):
        if c not in counts.columns:
            counts[c] = 0
    v = len(counts)
    p_s = (counts[0] + alpha) / (counts[0].sum() + alpha * v)
    p_u = (counts[1] + alpha) / (counts[1].sum() + alpha * v)
    lo = np.log(p_s / p_u)
    return dict(zip(lo.index, lo.to_numpy()))


def mean_log_odds(events: pd.DataFrame, table: dict) -> pd.Series:
    pairs = _pairs(events, include_start_end=True)
    pairs = pairs[pairs["target"] != END]
    if pairs.empty:
        return pd.Series(dtype=float)
    key = pd.Series(list(zip(pairs["source"], pairs["target"])), index=pairs.index)
    vals = key.map(table).fillna(0.0)
    return vals.groupby(pairs["case_id"], observed=True).mean()


# --------------------------------------------------------------------------
# Variants and motifs
# --------------------------------------------------------------------------
def collapsed_sequences(events: pd.DataFrame) -> pd.Series:
    """Per case, the activity sequence with consecutive repeats removed."""
    ev = events.sort_values(["case_id", "timestamp"], kind="mergesort")
    cid = ev["case_id"].astype(str).to_numpy()
    act = ev["activity"].astype(str).to_numpy()
    if len(cid) == 0:
        return pd.Series(dtype=object)
    keep = np.ones(len(cid), dtype=bool)
    keep[1:] = (cid[1:] != cid[:-1]) | (act[1:] != act[:-1])
    cid, act = cid[keep], act[keep]
    starts = np.r_[0, np.flatnonzero(cid[1:] != cid[:-1]) + 1]
    ends = np.r_[starts[1:], len(cid)]
    return pd.Series([act[a:b].tolist() for a, b in zip(starts, ends)], index=cid[starts], dtype=object)


def prefix_variants(events: pd.DataFrame, length: int) -> pd.Series:
    seqs = collapsed_sequences(events)
    return seqs.map(lambda s: " > ".join(map(str, s[:length])))


def variant_table(variants: pd.Series, labels: pd.Series, top_n: int) -> pd.DataFrame:
    df = pd.DataFrame({"variant": variants, "label": labels.reindex(variants.index)})
    df = df.dropna()
    g = df.groupby("variant", observed=True)["label"]
    out = pd.DataFrame({"n_learners": g.size(), "unsuccessful_rate": g.mean()})
    out["share"] = out["n_learners"] / max(len(df), 1)
    return (out.sort_values("n_learners", ascending=False).head(top_n)
            .reset_index())


def ngram_motifs(seqs: pd.Series, labels: pd.Series, modules: pd.Series,
                 n: int, min_support: int) -> pd.DataFrame:
    """Recurring n-step motifs and their association with poor outcomes.

    Lift compares the observed unsuccessful rate among learners showing the
    motif with the rate expected from their modules' base rates, so the
    association is adjusted for differences between modules (the
    operational definition of an *ineffective pathway*).
    """
    base = labels.groupby(modules, observed=True).mean()
    rows = []
    for cid, s in seqs.items():
        if len(s) < n:
            continue
        grams = {tuple(s[i:i + n]) for i in range(len(s) - n + 1)}
        for gr in grams:
            rows.append((cid, " > ".join(map(str, gr))))
    if not rows:
        return pd.DataFrame(columns=["motif", "n_learners", "unsuccessful_rate",
                                     "expected_rate", "lift"])
    m = pd.DataFrame(rows, columns=["case_id", "motif"])
    m["label"] = m["case_id"].map(labels)
    m["expected"] = m["case_id"].map(modules).map(base)
    g = m.groupby("motif", observed=True)
    out = pd.DataFrame({"n_learners": g.size(), "unsuccessful_rate": g["label"].mean(),
                        "expected_rate": g["expected"].mean()})
    out = out[out["n_learners"] >= min_support]
    out["lift"] = out["unsuccessful_rate"] / out["expected_rate"].replace(0, np.nan)
    return out.sort_values("lift", ascending=False).reset_index()


# --------------------------------------------------------------------------
# PM4Py integration
# --------------------------------------------------------------------------
def pm4py_available() -> bool:
    try:
        import pm4py  # noqa: F401
        return True
    except Exception:
        return False


def _pm4py_df(events: pd.DataFrame):
    import pm4py
    df = events[["case_id", "activity", "timestamp"]].copy()
    df["case_id"] = df["case_id"].astype(str)
    df["activity"] = df["activity"].astype(str)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return pm4py.format_dataframe(df, case_id="case_id", activity_key="activity",
                                  timestamp_key="timestamp")


def trim_cases(events: pd.DataFrame, max_events: int) -> pd.DataFrame:
    ev = events.sort_values(["case_id", "timestamp"], kind="mergesort")
    pos = ev.groupby("case_id", observed=True).cumcount()
    return ev[pos < max_events]


def petri_to_graph(net, im, fm) -> dict:
    """Serialise a PM4Py Petri net into plain nodes/edges for plotting."""
    ids: dict[int, str] = {}
    nodes = []
    for i, p in enumerate(net.places):
        nid = f"p{i}"
        ids[id(p)] = nid
        kind = "source" if p in im else ("sink" if p in fm else "place")
        nodes.append({"id": nid, "label": "", "kind": kind})
    for i, t in enumerate(net.transitions):
        nid = f"t{i}"
        ids[id(t)] = nid
        nodes.append({"id": nid, "label": t.label or "", "kind": "transition" if t.label else "silent"})
    edges = [{"source": ids[id(a.source)], "target": ids[id(a.target)]} for a in net.arcs]
    return {"nodes": nodes, "edges": edges}


def discover_inductive(events: pd.DataFrame, noise: float) -> dict[str, Any] | None:
    """Inductive Miner (infrequent) via PM4Py. Returns None on failure."""
    if events.empty or not pm4py_available():
        return None
    try:
        import pm4py
        df = _pm4py_df(events)
        tree = pm4py.discover_process_tree_inductive(df, noise_threshold=noise)
        net, im, fm = pm4py.convert_to_petri_net(tree)
        return {"net": net, "im": im, "fm": fm, "tree": str(tree),
                "graph": petri_to_graph(net, im, fm)}
    except Exception as exc:  # pragma: no cover - depends on PM4Py install
        log.warning("PM4Py Inductive Miner failed (%s); using DFG measures only", exc)
        return None


def token_replay(events: pd.DataFrame, model: dict) -> dict[str, Any] | None:
    """Token-based replay fitness and precision via PM4Py."""
    if model is None or events.empty:
        return None
    try:
        import pm4py
        df = _pm4py_df(events)
        fit = pm4py.fitness_token_based_replay(df, model["net"], model["im"], model["fm"])
        prec = pm4py.precision_token_based_replay(df, model["net"], model["im"], model["fm"])
        return {"fitness": float(fit.get("log_fitness", np.nan)),
                "avg_trace_fitness": float(fit.get("average_trace_fitness", np.nan)),
                "perc_fit_traces": float(fit.get("perc_fit_traces", np.nan)),
                "precision": float(prec)}
    except Exception as exc:  # pragma: no cover
        log.warning("PM4Py token replay failed (%s)", exc)
        return None


def per_case_token_fitness(events: pd.DataFrame, model: dict) -> pd.Series | None:
    """Per-learner token-replay fitness (optional, slower)."""
    if model is None or events.empty:
        return None
    try:
        import pm4py
        elog = pm4py.convert_to_event_log(_pm4py_df(events))
        diag = pm4py.conformance_diagnostics_token_based_replay(
            elog, model["net"], model["im"], model["fm"])
        ids = [tr.attributes["concept:name"] for tr in elog]
        return pd.Series([d["trace_fitness"] for d in diag], index=ids, dtype=float)
    except Exception as exc:  # pragma: no cover
        log.warning("PM4Py per-trace replay failed (%s)", exc)
        return None


# --------------------------------------------------------------------------
# Time-limited PM4Py jobs
# --------------------------------------------------------------------------
# PM4Py's Inductive Miner and token replay run in a separate process with a
# time limit. Token-replay *precision* replays every prefix of every trace and
# can take hours on long OULAD traces; a time limit guarantees the analysis
# always finishes. A job that exceeds its limit is stopped and recorded, and
# the DFG-based measures (computed on all learners) remain available.

def pm4py_installed() -> bool:
    """Check for PM4Py without importing it (importing is slow)."""
    import importlib.util
    try:
        return importlib.util.find_spec("pm4py") is not None
    except Exception:
        return False


def pm4py_sample(events: pd.DataFrame, ids, max_steps: int) -> pd.DataFrame:
    """Collapsed traces (consecutive repeats merged), first `max_steps` steps,
    as a small plain-text frame that is cheap to send to a worker process."""
    ev = events[events["case_id"].isin(set(ids))]
    seqs = collapsed_sequences(ev)
    rows = []
    for cid, seq in seqs.items():
        for k, a in enumerate(seq[:max_steps]):
            rows.append((str(cid), str(a), k))
    df = pd.DataFrame(rows, columns=["case_id", "activity", "step"])
    df["timestamp"] = pd.Timestamp("2013-01-01") + pd.to_timedelta(df["step"], unit="min")
    return df[["case_id", "activity", "timestamp"]]


def _job_models(logs: dict, noise: float) -> dict:
    """Discover an IMf model per group and replay every group's log on every model."""
    out = {"models": {}, "fitness": {}}
    found = {}
    for g, ev in logs.items():
        m = discover_inductive(ev, noise)
        if m is None:
            raise RuntimeError(f"Inductive Miner failed for group {g}")
        found[g] = m
        out["models"][g] = {"tree": m["tree"], "graph": m["graph"], "n_cases": int(ev["case_id"].nunique())}
    import pm4py
    for mg, m in found.items():
        for lg, ev in logs.items():
            fit = pm4py.fitness_token_based_replay(_pm4py_df(ev), m["net"], m["im"], m["fm"])
            out["fitness"][f"{mg}|{lg}"] = {
                "token_fitness": float(fit.get("log_fitness", np.nan)),
                "perc_fit_traces": float(fit.get("perc_fit_traces", np.nan))}
    return out


def _job_precision(logs: dict, noise: float, max_cases: int) -> dict:
    import pm4py
    out = {}
    models = {g: discover_inductive(ev, noise) for g, ev in logs.items()}
    for mg, m in models.items():
        if m is None:
            continue
        for lg, ev in logs.items():
            ids = sorted(ev["case_id"].unique())[:max_cases]
            sub = ev[ev["case_id"].isin(ids)]
            out[f"{mg}|{lg}"] = float(pm4py.precision_token_based_replay(_pm4py_df(sub), m["net"], m["im"], m["fm"]))
    return out


def _job_selftest(seconds: float) -> dict:
    import time
    time.sleep(seconds)
    return {"slept": seconds}


_JOBS = {"models": _job_models, "precision": _job_precision, "selftest": _job_selftest}


def _watch_parent() -> None:
    """Exit if the process that started this worker disappears (e.g. Cancel)."""
    import multiprocessing as mp
    import os
    import threading
    import time
    parent = mp.parent_process()
    if parent is None:
        return

    def loop():
        while True:
            time.sleep(2)
            if not parent.is_alive():
                os._exit(0)
    threading.Thread(target=loop, daemon=True).start()


def _worker(kind: str, payload: dict, q) -> None:
    import os
    import sys
    os.environ["TQDM_DISABLE"] = "1"
    if sys.stdout is None or sys.stderr is None:      # windowed .exe has no console
        sink = open(os.devnull, "w")
        sys.stdout = sys.stdout or sink
        sys.stderr = sys.stderr or sink
    _watch_parent()
    try:
        q.put(("ok", _JOBS[kind](**payload)))
    except Exception as exc:  # report, never crash the analysis
        q.put(("error", f"{type(exc).__name__}: {exc}"))


def run_guarded(kind: str, payload: dict, time_limit: float) -> tuple[str, object, float]:
    """Run a PM4Py job in a separate process with a time limit.

    Returns (status, result, seconds) where status is 'ok', 'timeout' or 'error'.
    """
    import multiprocessing as mp
    import queue as _queue
    import time
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(kind, payload, q), daemon=True)
    start = time.time()
    proc.start()
    status, result = "timeout", None
    try:
        status, result = q.get(timeout=time_limit)
    except _queue.Empty:
        pass
    finally:
        if proc.is_alive():
            proc.terminate()
        proc.join(10)
    return status, result, time.time() - start


# --------------------------------------------------------------------------
# Intended course structure
# --------------------------------------------------------------------------
def intended_trace(vle: pd.DataFrame, assessments: pd.DataFrame, module: str,
                   presentation: str, amap: dict, canonical: list[str]) -> tuple[list[str], float]:
    """Reconstruct the designed pathway from planned weeks (vle.week_from)
    and assessment due dates. Returns (trace, coverage of planned sites)."""
    v = vle[(vle["code_module"] == module) & (vle["code_presentation"] == presentation)]
    a = assessments[(assessments["code_module"] == module)
                    & (assessments["code_presentation"] == presentation)]
    if v.empty:
        return [], 0.0
    coverage = float(v["week_from"].notna().mean())
    planned = v.dropna(subset=["week_from"]).copy()
    planned["activity"] = planned["activity_type"].map(lambda t: amap.get(t, "Other"))
    planned["week"] = planned["week_from"].astype(int)
    rank = {x: i for i, x in enumerate(canonical)}
    sub = a.dropna(subset=["date"]).copy()
    sub["week"] = (sub["date"].clip(lower=0) // 7).astype(int)
    sub["activity"] = sub["assessment_type"].map(
        {"TMA": "Submit TMA", "CMA": "Submit CMA", "Exam": "Submit Exam"})
    weeks = sorted(set(planned["week"]).union(set(sub["week"])))
    trace: list[str] = ["Homepage"]
    for w in weeks:
        acts = set(planned.loc[planned["week"] == w, "activity"]) | {"Homepage"}
        acts = sorted(acts, key=lambda x: rank.get(x, 99))
        acts += list(sub.loc[sub["week"] == w, "activity"])
        trace.extend(acts)
    return trace, coverage


def trace_edges(trace: list[str]) -> set[tuple[str, str]]:
    if not trace:
        return set()
    seq = [START] + trace
    return set(zip(seq[:-1], seq[1:]))
