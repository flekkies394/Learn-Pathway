"""End-to-end pipeline (CRISP-DM: data understanding -> deployment).

Run from the project root:
    python run_pipeline.py                # full run with config/config.yaml
    python run_pipeline.py --synthetic    # force demo data

All outputs are written to `artifacts/` and read by the dashboard through
`pathways.artifacts.ArtifactStore` (the dashboard never recomputes models).
"""
from __future__ import annotations

import gc
import platform
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import __version__
from . import process_mining as pm
from .config import PROJECT_ROOT, activity_map, config_hash, resolve_path
from .data_loader import load_oulad, raw_files_status
from .evaluation import disparity_summary, run_cutoff, subgroup_metrics
from .explain import explain, support_level
from .features import build_feature_table
from .hmm import (decode_batched, hmmlearn_available, label_states, low_engagement_states,
                  order_by_engagement, select_model)
from .preprocessing import (assessment_events, build_cohort, build_event_log,
                            build_weekly_sequences, daily_with_cases, event_log_summary,
                            hmm_matrix, hmm_observation_columns, sequences_from_long)
from .synthetic import generate, is_synthetic
from .utils import get_logger, save_json, save_pickle, save_table, timed

log = get_logger("pathways.pipeline")
GROUP_NAMES = {0: "Successful", 1: "Unsuccessful"}


# --------------------------------------------------------------------------
# Data source
# --------------------------------------------------------------------------
def resolve_data_dir(cfg: dict, force_synthetic: bool = False) -> tuple[Path, str]:
    raw = resolve_path(cfg, "raw_data")
    synth_dir = (Path(cfg["paths"]["synthetic"]) if cfg["paths"].get("synthetic")
                 else PROJECT_ROOT / "data" / "synthetic")
    source = "synthetic" if force_synthetic else cfg["data"].get("source", "auto")
    have_oulad = all(raw_files_status(raw).values()) and not is_synthetic(raw)
    if source == "oulad" and not have_oulad:
        raise FileNotFoundError(
            f"Data files not found in {raw}. Download them from "
            "https://analyse.kmi.open.ac.uk/open-dataset and unzip the seven CSV files there.")
    if source in ("oulad", "auto") and have_oulad:
        return raw, "Imported data"
    if source == "auto":
        log.warning("Data files not found in %s -> running on demonstration data. "
                    "Results are NOT research findings.", raw)
    if not all(raw_files_status(synth_dir).values()):
        sc = cfg["synthetic"]
        log.info("Generating demonstration data in %s ...", synth_dir)
        generate(synth_dir, int(sc["n_students"]), sc["modules"], sc["presentations"],
                 int(cfg["project"]["seed"]))
    return synth_dir, "Demonstration data"


# --------------------------------------------------------------------------
# RQ1 - process mining
# --------------------------------------------------------------------------
def run_process_mining(events: pd.DataFrame, cohort: pd.DataFrame, data, cfg: dict,
                       out: Path, prog=None) -> dict:
    pc = cfg["process_mining"]
    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)
    labels = cohort.set_index("case_id")["label"]
    module_of = cohort.set_index("case_id")["code_module"]
    ev_module = events["case_id"].astype(str).map(module_of).to_numpy()
    ev_label = events["case_id"].astype(str).map(labels).to_numpy()
    use_pm4py = bool(pc.get("use_pm4py", True)) and pm.pm4py_installed()
    limit = float(pc.get("pm4py_time_limit_seconds", 120))
    if not pm.pm4py_installed():
        log.warning("PM4Py not installed: Inductive Miner and token replay skipped "
                    "(DFG-based measures still computed).")
    elif not use_pm4py:
        log.info("  PM4Py formal models switched off in the options (DFG-based measures only).")

    dfgs, profiles, variants, conf, intended, pm_status = [], [], [], [], [], []
    models_json: dict[str, dict] = {}
    amap = activity_map(cfg)
    modules = sorted(cohort["code_module"].unique())
    for mi, module in enumerate(modules):
        if prog:
            prog.sub(mi / len(modules), f"module {module} ({mi + 1} of {len(modules)})")
        log.info("  RQ1 module %s (%d of %d)", module, mi + 1, len(modules))
        in_mod = ev_module == module
        mev = events[in_mod]
        mlab = ev_label[in_mod]
        group_ev = {}
        for lab, gname in GROUP_NAMES.items():
            gev = mev[mlab == lab]
            group_ev[gname] = gev
            d = pm.directly_follows(gev)
            d.insert(0, "group", gname); d.insert(0, "module", module)
            dfgs.append(d)
            prof = pm.activity_profile(gev)
            prof.insert(0, "group", gname); prof.insert(0, "module", module)
            profiles.append(prof)

        var = pm.prefix_variants(mev, int(pc["variant_prefix_length"]))
        vt = pm.variant_table(var, labels, int(pc["top_variants"]))
        vt.insert(0, "module", module)
        variants.append(vt)

        # PM4Py formal models on a bounded sample, in time-limited worker processes
        fitness, precision, status = {}, {}, {"module": module}
        if use_pm4py and all(len(g) for g in group_ev.values()):
            logs = {}
            for gname, gev in group_ev.items():
                ids = np.asarray(gev["case_id"].astype(str).unique())
                n = min(len(ids), int(pc.get("pm4py_cases_per_group", 150)))
                pick = rng.choice(ids, n, replace=False) if len(ids) > n else ids
                logs[gname] = pm.pm4py_sample(gev, pick, int(pc.get("pm4py_max_steps", 60)))
            st_m, res_m, secs = pm.run_guarded("models", {"logs": logs, "noise": float(pc["noise_threshold"])}, limit)
            status.update(models=st_m, models_seconds=round(secs, 1))
            log.info("    Inductive Miner + token-replay fitness: %s (%.0fs)", st_m, secs)
            if st_m == "ok":
                for g, m in res_m["models"].items():
                    models_json[f"{module}|{g}"] = m
                fitness = res_m["fitness"]
                st_p, res_p, secs = pm.run_guarded(
                    "precision", {"logs": logs, "noise": float(pc["noise_threshold"]),
                                  "max_cases": int(pc.get("pm4py_precision_cases", 50))}, limit)
                status.update(precision=st_p, precision_seconds=round(secs, 1))
                log.info("    Token-replay precision: %s (%.0fs)", st_p, secs)
                if st_p == "ok":
                    precision = res_p
            elif st_m == "error":
                log.warning("    PM4Py reported: %s", res_m)
        else:
            status.update(models="not run", precision="not run")
        pm_status.append(status)

        # conformance: every model group x every log group
        for mg in GROUP_NAMES.values():
            ref = pm.reference_edges(group_ev[mg], float(pc["reference_edge_support"]))
            dist = pm.edge_distribution(group_ev[mg])
            for lg in GROUP_NAMES.values():
                fit = pm.dfg_fitness(group_ev[lg], ref)
                sc = pm.stochastic_conformance(group_ev[lg], dist)
                row = {"module": module, "model_group": mg, "log_group": lg,
                       "dfg_fitness": float(fit.mean()) if len(fit) else np.nan,
                       "stochastic_conformance": float(sc.mean()) if len(sc) else np.nan,
                       "n_cases": int(group_ev[lg]["case_id"].nunique())}
                key = f"{mg}|{lg}"
                if key in fitness:
                    row.update(fitness[key])
                if key in precision:
                    row["token_precision"] = precision[key]
                conf.append(row)

        # conformance with the intended course structure
        pres = sorted(cohort.loc[cohort["code_module"] == module, "code_presentation"].unique())
        trace, cov = pm.intended_trace(data.vle, data.assessments, module, pres[0], amap,
                                       cfg["event_log"]["canonical_order"])
        row = {"module": module, "presentation": pres[0], "planned_site_coverage": cov,
               "intended_trace": " > ".join(trace[:60]) + (" ..." if len(trace) > 60 else ""),
               "usable": cov >= float(pc["intended_min_coverage"])}
        if row["usable"]:
            edges = pm.trace_edges(trace)
            for lab, gname in GROUP_NAMES.items():
                f = pm.dfg_fitness(group_ev[gname], edges, allow_self_loops=True)
                row[f"fitness_{gname.lower()}"] = float(f.mean()) if len(f) else np.nan
        intended.append(row)
        del mev, group_ev

    if prog:
        prog.sub(0.97, "recurring motifs")
    seqs = pm.collapsed_sequences(events)
    motifs = pm.ngram_motifs(seqs, labels, module_of, int(pc["motif_length"]),
                             int(pc["motif_min_support"]))
    res = {
        "dfg_edges": pd.concat(dfgs, ignore_index=True),
        "activity_profile": pd.concat(profiles, ignore_index=True),
        "variants": pd.concat(variants, ignore_index=True),
        "conformance": pd.DataFrame(conf),
        "intended_structure": pd.DataFrame(intended),
        "activity_motifs": motifs.head(200),
        "pm4py_status": pd.DataFrame(pm_status),
    }
    for name, df in res.items():
        save_table(df, out / "process" / name)
    save_json(models_json, out / "process" / "models.json")
    return {"pm4py_used": bool(models_json), **res}


def run_sensitivity(daily_cases, assess_ev, cohort, cfg, out: Path) -> pd.DataFrame:
    """How much do RQ1 conclusions depend on the within-day ordering rule?"""
    ec = cfg["event_log"]
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    ids = cohort["case_id"].to_numpy()
    n = min(len(ids), int(ec["sensitivity_sample_cases"]))
    sample = set(rng.choice(ids, n, replace=False))
    coh = cohort[cohort["case_id"].isin(sample)]
    dc = daily_cases[daily_cases["case_id"].isin(sample)]
    ae = assess_ev[assess_ev["case_id"].isin(sample)]
    labels = coh.set_index("case_id")["label"]
    support = float(cfg["process_mining"]["reference_edge_support"])
    results, logs = [], {}
    for rule in ec["sensitivity_rules"]:
        logs[rule] = build_event_log(dc, ae, coh, cfg, rule=rule)
    base = logs["canonical"] if "canonical" in logs else next(iter(logs.values()))
    base_dfg = pm.directly_follows(base)
    base_edges = set(zip(*[base_dfg.loc[base_dfg["case_share"] >= support, c]
                           for c in ("source", "target")]))
    base_var = pm.prefix_variants(base, int(cfg["process_mining"]["variant_prefix_length"]))
    for rule, ev in logs.items():
        d = pm.directly_follows(ev)
        edges = set(zip(*[d.loc[d["case_share"] >= support, c] for c in ("source", "target")]))
        union = base_edges | edges
        jac = len(base_edges & edges) / len(union) if union else 1.0
        m = base_dfg.merge(d, on=["source", "target"], how="outer", suffixes=("_a", "_b")).fillna(0)
        corr = float(m["count_a"].corr(m["count_b"], method="spearman")) if len(m) > 2 else np.nan
        succ = labels.index[labels == 0]
        fit = pm.stochastic_conformance(ev, pm.edge_distribution(ev[ev["case_id"].isin(succ)]))
        gap = float(fit[fit.index.map(labels) == 0].mean() - fit[fit.index.map(labels) == 1].mean())
        var = pm.prefix_variants(ev, int(cfg["process_mining"]["variant_prefix_length"]))
        changed = float((var.reindex(base_var.index) != base_var).mean())
        results.append({"rule": rule, "n_cases": n, "n_edges": len(edges),
                        "edge_jaccard_vs_canonical": jac,
                        "edge_frequency_spearman": corr,
                        "fitness_gap_successful_minus_unsuccessful": gap,
                        "variants_changed_vs_canonical": changed})
    df = pd.DataFrame(results)
    save_table(df, out / "data" / "ordering_sensitivity")
    return df


# --------------------------------------------------------------------------
# RQ2 - HMM
# --------------------------------------------------------------------------
def short_label(label: str) -> str:
    return label.split(",")[0].split(" or ")[0].replace(" engagement", "")


def run_hmm(weekly: pd.DataFrame, cohort: pd.DataFrame, events: pd.DataFrame,
            cfg: dict, out: Path, prog=None) -> dict:
    hc = cfg["hmm"]
    seed = int(cfg["project"]["seed"])
    cols = hmm_observation_columns(cfg)
    X_long = hmm_matrix(weekly, cfg)

    train_ids = cohort.loc[cohort["split"] == "train", "case_id"].to_numpy()
    rng = np.random.default_rng(seed)
    if len(train_ids) > int(hc["max_train_sequences"]):
        train_ids = rng.choice(train_ids, int(hc["max_train_sequences"]), replace=False)
    _, tr_seqs = sequences_from_long(X_long[X_long["case_id"].isin(set(train_ids))], cols)
    log.info("  fitting HMMs on %d training sequences (%d weekly observations)",
             len(tr_seqs), sum(len(s) for s in tr_seqs))
    params, selection, backend = select_model(
        tr_seqs, cfg, seed, on_k=(lambda f, d: prog.sub(0.8 * f, d)) if prog else None)
    if prog:
        prog.sub(0.82, "decoding all learners")
    params, _ = order_by_engagement(params, cols)
    k = params.n_states
    labels = label_states(params, cols)
    low = low_engagement_states(k, float(hc["low_state_fraction"]))

    ids, seqs = sequences_from_long(X_long, cols)
    paths, filt, lls = decode_batched(params, seqs)
    lengths = np.array([len(s) for s in seqs])
    states = pd.DataFrame({
        "case_id": np.repeat(ids, lengths),
        "week": np.concatenate([np.arange(n) for n in lengths]),
        "state": np.concatenate(paths),
        "online_state": np.concatenate([f.argmax(axis=1) for f in filt]),
    })
    pmat = np.vstack(filt)
    for j in range(k):
        states[f"p_state_{j}"] = pmat[:, j].astype("float32")

    meta = cohort.set_index("case_id")[["code_module", "label"]]
    st = states.join(meta, on="case_id")
    st["group"] = st["label"].map(GROUP_NAMES)

    # occupancy of states over time by outcome group
    dist = (st.groupby(["code_module", "group", "week", "state"], observed=True).size()
            .rename("n").reset_index())
    tot = dist.groupby(["code_module", "group", "week"], observed=True)["n"].transform("sum")
    dist["share"] = dist["n"] / tot
    allm = st.groupby(["group", "week", "state"], observed=True).size().rename("n").reset_index()
    allm["share"] = allm["n"] / allm.groupby(["group", "week"], observed=True)["n"].transform("sum")
    allm.insert(0, "code_module", "All modules")
    dist = pd.concat([allm, dist], ignore_index=True)

    # empirical transition matrices by outcome
    st = st.sort_values(["case_id", "week"])
    nxt = st.groupby("case_id", observed=True)["state"].shift(-1)
    tr = st.assign(to=nxt).dropna(subset=["to"])
    tr["to"] = tr["to"].astype(int)
    trans = tr.groupby(["group", "state", "to"], observed=True).size().rename("count").reset_index()
    trans["prob"] = trans["count"] / trans.groupby(["group", "state"], observed=True)["count"].transform("sum")

    # trajectory clusters (state shares in early / middle / late thirds)
    st["third"] = np.minimum((st["week"] / (st.groupby("case_id", observed=True)["week"].transform("max") + 1)
                              * 3).astype(int), 2)
    shares = (st.groupby(["case_id", "third", "state"], observed=True).size().unstack(fill_value=0))
    shares = shares.div(shares.sum(axis=1), axis=0).unstack(fill_value=0).fillna(0)
    shares.columns = [f"s{s}_t{t}" for s, t in shares.columns]
    kc = int(hc["trajectory_clusters"])
    km = KMeans(n_clusters=kc, n_init=10, random_state=seed).fit(shares.to_numpy())
    clus = pd.DataFrame({"case_id": shares.index, "cluster": km.labels_})
    clus = clus.join(meta, on="case_id")
    names = {}
    short = [short_label(lab["label"]) for lab in labels]
    for c in range(kc):
        centre = km.cluster_centers_[c]
        early = max(range(k), key=lambda s: centre[shares.columns.get_loc(f"s{s}_t0")]
                    if f"s{s}_t0" in shares.columns else -1)
        late = max(range(k), key=lambda s: centre[shares.columns.get_loc(f"s{s}_t2")]
                   if f"s{s}_t2" in shares.columns else -1)
        names[c] = (f"Consistently {short[early].lower()}" if early == late
                    else f"{short[early]} to {short[late].lower()}")
    clus["trajectory"] = clus["cluster"].map(names)
    csum = clus.groupby(["cluster", "trajectory"], observed=True).agg(
        n_learners=("case_id", "size"), unsuccessful_rate=("label", "mean")).reset_index()
    centres = pd.DataFrame(km.cluster_centers_, columns=shares.columns)
    centres["cluster"] = range(kc)
    csum = csum.merge(centres, on="cluster")

    # state motifs (collapsed state sequences) associated with poor outcomes
    seq_states = (st.sort_values(["case_id", "week"]).groupby("case_id", observed=True)["state"]
                  .agg(lambda s: [f"S{x + 1}" for i, x in enumerate(s)
                                  if i == 0 or x != s.iloc[i - 1]]))
    motifs = pm.ngram_motifs(seq_states, cohort.set_index("case_id")["label"],
                             cohort.set_index("case_id")["code_module"], 3,
                             int(cfg["process_mining"]["motif_min_support"]))
    motifs["motif_named"] = motifs["motif"].map(
        lambda m: " > ".join(short[int(x[1:]) - 1] for x in m.split(" > ")))

    # flows between selected weeks (for Sankey diagrams)
    fw = [w for w in hc["flow_weeks"]]
    wide = st[st["week"].isin(fw)].pivot_table(index="case_id", columns="week",
                                               values="state", aggfunc="first")
    flows = []
    for a, b in zip(fw[:-1], fw[1:]):
        if a in wide and b in wide:
            pair = wide[[a, b]].dropna().astype(int).join(meta["label"])
            f = pair.groupby([a, b, "label"], observed=True).size().rename("n").reset_index()
            f.columns = ["from_state", "to_state", "label", "n"]
            f["from_week"], f["to_week"] = a, b
            flows.append(f)
    flows = pd.concat(flows, ignore_index=True) if flows else pd.DataFrame()

    # annotate the event log with decoded states -> state-specific process maps.
    # Done one module at a time to keep memory low on the full OULAD.
    if prog:
        prog.sub(0.9, "state-annotated process maps")
    state_lookup = states.set_index(["case_id", "week"])["state"]
    ev_module = events["case_id"].astype(str).map(cohort.set_index("case_id")["code_module"]).to_numpy()
    sdfg, mixes = [], []
    for module in sorted(cohort["code_module"].unique()):
        sub = events.loc[ev_module == module, ["case_id", "activity", "timestamp", "week"]].copy()
        sub["case_id"] = sub["case_id"].astype(str)
        sub["activity"] = sub["activity"].astype(str)
        key = pd.MultiIndex.from_arrays([sub["case_id"], sub["week"].astype(int)])
        sub["state"] = state_lookup.reindex(key).to_numpy()
        sub = sub.dropna(subset=["state"])
        sub["state"] = sub["state"].astype(int)
        for s_, g in sub.groupby("state", observed=True):
            d = pm.directly_follows(g, include_start_end=False)
            d.insert(0, "state", s_); d.insert(0, "code_module", module)
            sdfg.append(d)
        m = sub.groupby(["state", "activity"], observed=True).size().rename("events").reset_index()
        m.insert(0, "code_module", module)
        mixes.append(m)
        del sub
    sdfg = pd.concat(sdfg, ignore_index=True) if sdfg else pd.DataFrame()
    mix = pd.concat(mixes, ignore_index=True) if mixes else pd.DataFrame(
        columns=["code_module", "state", "activity", "events"])
    mix["share"] = mix["events"] / mix.groupby(["code_module", "state"], observed=True)["events"].transform("sum")

    emis = []
    for s in range(k):
        for j, c in enumerate(cols):
            m = params.means[s, j]
            emis.append({"state": s, "feature": c.replace("clicks_", ""),
                         "mean_observation": m,
                         "natural_value": float(np.expm1(max(m, 0))) if c.startswith("clicks_") else float(m),
                         "unit": "clicks / week" if c.startswith("clicks_") else "days / week"})

    hmm_info = {
        "n_states": k, "backend": backend, "feature_columns": cols,
        "states": labels, "short_labels": short, "low_states": low,
        "params": params.to_dict(), "n_train_sequences": len(tr_seqs),
        "selection_rule": hc.get("selection", "bic"),
    }
    save_json(hmm_info, out / "hmm" / "model.json")
    save_table(selection, out / "hmm" / "selection")
    save_table(states, out / "hmm" / "states")
    save_table(dist, out / "hmm" / "state_distribution")
    save_table(trans, out / "hmm" / "transitions_by_outcome")
    save_table(clus[["case_id", "cluster", "trajectory"]], out / "hmm" / "trajectory_clusters")
    save_table(csum, out / "hmm" / "cluster_summary")
    save_table(motifs.head(100), out / "hmm" / "state_motifs")
    save_table(flows, out / "hmm" / "state_flows")
    save_table(sdfg, out / "hmm" / "state_dfg")
    save_table(mix, out / "hmm" / "state_activity_mix")
    save_table(pd.DataFrame(emis), out / "hmm" / "emissions")
    return {"params": params, "X_long": X_long, "info": hmm_info, "selection": selection}


# --------------------------------------------------------------------------
# RQ3 - early detection, fairness and tutor explanations
# --------------------------------------------------------------------------
PEER_COLS = ["stochastic_conformance", "clicks_total", "clicks_Content", "clicks_Quiz", "clicks_Forum",
             "clicks_Homepage", "clicks_Collaboration", "active_days", "clicks_last_week",
             "weeks_active_share", "longest_gap_days", "dfg_fitness", "days_since_last_activity"]


def run_detection(cohort, weekly, X_long, events, data, params, hmm_info, cfg, out: Path, prog=None) -> dict:
    ed = cfg["early_detection"]
    metrics, preds, rocs, imps, comps, support, peers = [], [], [], [], [], [], []
    dm, dfs = ed["dashboard_model"], ed["dashboard_feature_set"]
    cutoffs = [int(c) for c in ed["cutoff_weeks"]]
    for ci, c in enumerate(cutoffs):
        if prog:
            prog.sub(ci / (len(cutoffs) + 0.5), f"week {c} features and models ({ci + 1} of {len(cutoffs)})")
        log.info("  cutoff week %d: building leakage-safe features", c)
        table, sets, refs, online = build_feature_table(
            c, cohort, weekly, X_long, events, data.assessments, data.student_assessment,
            params, cfg)
        save_table(table, out / "detection" / f"features_w{c}")
        save_json({"feature_sets": sets, "reference_edges": refs},
                  out / "detection" / f"feature_sets_w{c}.json")
        res = run_cutoff(table, sets, c, cfg, log)
        metrics.append(res["metrics"]); preds.append(res["predictions"])
        rocs.append(res["roc"]); imps.append(res["importance"]); comps.append(res["comparisons"])

        score = res["fitted"][(dm, dfs)]
        expl_model = res["fitted"].get(("logistic_regression", dfs), score)
        save_pickle(score, out / "detection" / "models" / f"{dm}_{dfs}_w{c}.joblib")

        train = table[table["split"] == "train"]
        test = table[table["split"] == "test"].reset_index(drop=True)
        peer = (train[train["label"] == 0].groupby("code_module", observed=True)[
            [p for p in PEER_COLS if p in train.columns]].median())
        pr = peer.reset_index().melt(id_vars="code_module", var_name="feature", value_name="value")
        pr["cutoff_week"] = c
        peers.append(pr)

        prob = score["model"].predict_proba(test[score["columns"]])[:, 1]
        parts = []
        for module, g in test.groupby("code_module", observed=True):
            e = explain(expl_model["model"], expl_model["columns"], g.reset_index(drop=True),
                        peer.loc[module] if module in peer.index else peer.median(),
                        c, hmm_info["short_labels"])
            parts.append(e)
        ex = pd.concat(parts, ignore_index=True)
        sl = test[["case_id", "code_module", "code_presentation", "final_result", "label",
                   "current_state_rank", "early_variant", "clicks_total", "active_days",
                   "days_since_last_activity", "missed_assessments", "dfg_fitness"]
                  + (["assessments_due"] if "assessments_due" in test.columns else [])].copy()
        sl["prob"] = prob
        sl["support_level"] = support_level(prob, score["threshold"], score["threshold_priority"])
        sl["cutoff_week"] = c
        sl = sl.merge(ex, on="case_id", how="left")
        support.append(sl)
        tst_ids = set(test["case_id"])
        save_table(online[online["case_id"].isin(tst_ids)], out / "detection" / f"online_states_w{c}")

    test_ids = set(cohort.loc[cohort["split"] == "test", "case_id"])
    horizon = 7 * max(int(c) for c in ed["cutoff_weeks"])
    save_table(events[events["case_id"].isin(test_ids) & (events["day"] < horizon)],
               out / "detection" / "test_events")
    preds = pd.concat(preds, ignore_index=True)
    res = {
        "metrics": pd.concat(metrics, ignore_index=True),
        "predictions": preds,
        "roc": pd.concat(rocs, ignore_index=True),
        "importance": pd.concat(imps, ignore_index=True),
        "comparisons": pd.concat(comps, ignore_index=True),
        "support_list": pd.concat(support, ignore_index=True),
        "peer_reference": pd.concat(peers, ignore_index=True),
    }
    for name, df in res.items():
        save_table(df, out / "detection" / name)

    if prog:
        prog.sub(0.95, "fairness audit")
    fc = cfg["fairness"]
    sub = subgroup_metrics(preds, cohort, fc["attributes"], int(fc["min_group_size"]))
    disp = disparity_summary(sub, float(fc["ratio_tolerance"]))
    save_table(sub, out / "fairness" / "subgroup_metrics")
    save_table(disp, out / "fairness" / "disparity")
    res.update({"subgroups": sub, "disparity": disp})
    return res


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
class _Progress:
    """Reports overall progress, including progress inside long steps."""

    def __init__(self, fn):
        self.fn, self.base, self.width, self.name = fn, 0.0, 0.0, ""

    def start(self, index: int, total: int, name: str):
        self.base, self.width, self.name = index / total, 1.0 / total, name
        if self.fn:
            self.fn(self.base, name)

    def sub(self, frac: float, detail: str):
        if self.fn:
            self.fn(self.base + self.width * min(max(frac, 0.0), 1.0), f"{self.name}: {detail}")


STEPS = ["Locate data", "Load and validate data tables", "Build cohort",
         "Construct day-level event log", "Build weekly observation sequences",
         "Event-ordering sensitivity analysis", "RQ1 process mining",
         "RQ2 hidden Markov models", "RQ3 early detection, fairness and explanations"]


def _publish(new: Path, final: Path) -> None:
    """Swap the finished results into place, keeping user-entered records."""
    keep = ("evaluation", "interventions")
    if final.exists():
        for name in keep:
            if (final / name).exists() and not (new / name).exists():
                shutil.move(str(final / name), str(new / name))
        old = final.parent / (final.name + "_previous")
        if old.exists():
            shutil.rmtree(old)
        final.rename(old)
        new.rename(final)
        shutil.rmtree(old, ignore_errors=True)
    else:
        new.rename(final)


def run(cfg: dict, force_synthetic: bool = False, progress=None) -> dict:
    """Run every step. `progress(fraction, step_name)` is called before each step."""
    prog = _Progress(progress)

    def step(name):
        prog.start(STEPS.index(name), len(STEPS), name)
        return timed(name, log, timings)

    final = resolve_path(cfg, "artifacts")
    # Write into a separate folder; previous results are only replaced when
    # this run finishes successfully (so a cancelled or failed run loses nothing).
    out = final.parent / (final.name + "_incoming")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    with step("Locate data"):
        raw_dir, source = resolve_data_dir(cfg, force_synthetic)
        log.info("  data source: %s (%s)", source, raw_dir)

    with step("Load and validate data tables"):
        data = load_oulad(raw_dir, cfg)
        save_table(data.validation, out / "data" / "validation_report")

    with step("Build cohort"):
        cohort, excluded = build_cohort(data.student_info, data.registration, data.courses, cfg)
        save_table(cohort, out / "data" / "cohort")
        save_table(excluded, out / "data" / "exclusions")
        log.info("  %d learner-module enrolments (cases); %d excluded",
                 len(cohort), int(excluded["n_excluded"].sum()) if len(excluded) else 0)

    with step("Construct day-level event log"):
        daily_cases = daily_with_cases(data.daily, cohort)
        assess_ev = assessment_events(data.student_assessment, data.assessments, cohort)
        events = build_event_log(daily_cases, assess_ev, cohort, cfg)
        save_table(events, out / "data" / "event_log")
        ev_summary = event_log_summary(events)
        log.info("  %s events for %s cases", f"{ev_summary['n_events']:,}",
                 f"{ev_summary['n_cases']:,}")

    with step("Build weekly observation sequences"):
        weekly = build_weekly_sequences(daily_cases, cohort, cfg)
        save_table(weekly, out / "data" / "weekly")

    with step("Event-ordering sensitivity analysis"):
        sens = run_sensitivity(daily_cases, assess_ev, cohort, cfg, out)

    # free large intermediate tables that later stages do not need
    del daily_cases, assess_ev
    data.daily = None
    gc.collect()

    with step("RQ1 process mining"):
        pm_res = run_process_mining(events, cohort, data, cfg, out, prog)

    with step("RQ2 hidden Markov models"):
        hmm_res = run_hmm(weekly, cohort, events, cfg, out, prog)
    gc.collect()

    with step("RQ3 early detection, fairness and explanations"):
        det = run_detection(cohort, weekly, hmm_res["X_long"], events, data,
                            hmm_res["params"], hmm_res["info"], cfg, out, prog)

    m = det["metrics"]
    best = (m[m["model"] == cfg["early_detection"]["dashboard_model"]]
            .pivot_table(index="cutoff_week", columns="feature_set", values="auc"))
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "version": __version__, "config_hash": config_hash(cfg), "config_path": cfg["_path"],
        "data_source": source, "data_dir": str(raw_dir),
        "n_cases": int(len(cohort)),
        "n_train": int((cohort["split"] == "train").sum()),
        "n_test": int((cohort["split"] == "test").sum()),
        "modules": sorted(cohort["code_module"].unique().tolist()),
        "presentations": sorted(cohort["code_presentation"].unique().tolist()),
        "unsuccessful_rate": float(cohort["label"].mean()),
        "outcomes": cohort["final_result"].value_counts().to_dict(),
        "event_log": ev_summary, "tie_breaking": cfg["event_log"]["tie_breaking"],
        "cutoff_weeks": [int(c) for c in cfg["early_detection"]["cutoff_weeks"]],
        "hmm": {k: hmm_res["info"][k] for k in ("n_states", "backend", "short_labels",
                                                 "low_states", "selection_rule")},
        "pm4py_used": pm_res["pm4py_used"],
        "hmmlearn_available": hmmlearn_available(),
        "auc_by_cutoff": best.round(4).to_dict(orient="index"),
        "timings_seconds": timings,
        "environment": {"python": platform.python_version(), "pandas": pd.__version__,
                        "numpy": np.__version__},
        "dashboard_model": cfg["early_detection"]["dashboard_model"],
        "dashboard_feature_set": cfg["early_detection"]["dashboard_feature_set"],
        "sensitivity_rules": sens["rule"].tolist(),
        "target_recall": float(cfg["early_detection"]["target_recall"]),
        "priority_recall": float(cfg["early_detection"]["priority_recall"]),
        "noise_threshold": float(cfg["process_mining"]["noise_threshold"]),
        "fairness_tolerance": float(cfg["fairness"]["ratio_tolerance"]),
    }
    save_json(manifest, out / "manifest.json")
    _publish(out, final)
    if progress:
        progress(1.0, "Finished")
    log.info("Pipeline complete. Results in %s", final)
    return manifest
