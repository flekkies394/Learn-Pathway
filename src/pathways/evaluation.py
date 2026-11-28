"""Component (v-b): models, temporal validation, bootstrap comparison and
subgroup fairness metrics (RQ3; ethics, Section 3.10).

* Logistic regression (interpretable) and random forest (non-linear),
  scikit-learn (Pedregosa et al., 2011).
* Temporal validation: fit on the 2013 presentations, evaluate on 2014.
* Decision threshold chosen on *training* out-of-fold predictions to reach
  a target recall for the unsuccessful class (missing a struggling learner
  costs more than a false alert), then applied unchanged to the test year.
* Bootstrapped 95% confidence intervals; paired bootstrap for differences
  between feature sets on the same test learners.
* Slicing analysis across demographic groups (Gardner, Brooks and Baker,
  2019; Baker and Hawn, 2022).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_LABELS = {"logistic_regression": "Logistic regression",
                "random_forest": "Random forest"}


def make_model(name: str, cfg: dict, seed: int):
    ed = cfg["early_detection"]
    if name == "logistic_regression":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=float(ed["logistic_regression"]["C"]),
                                       class_weight="balanced", max_iter=5000)),
        ])
    if name == "random_forest":
        rf = ed["random_forest"]
        return RandomForestClassifier(
            n_estimators=int(rf["n_estimators"]), max_depth=rf.get("max_depth"),
            min_samples_leaf=int(rf["min_samples_leaf"]),
            class_weight="balanced_subsample", n_jobs=int(rf.get("n_jobs", -1)),
            random_state=seed)
    raise ValueError(name)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def threshold_metrics(y: np.ndarray, flag: np.ndarray) -> dict:
    y = np.asarray(y).astype(bool)
    f = np.asarray(flag).astype(bool)
    tp = int((y & f).sum()); fp = int((~y & f).sum())
    fn = int((y & ~f).sum()); tn = int((~y & ~f).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(rec) else 0.0
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return {"precision": prec, "recall": rec, "f1": f1, "fpr": fpr,
            "flag_rate": float(f.mean()) if len(f) else float("nan"),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def threshold_for_recall(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold whose recall on (y, p) reaches `target`."""
    y = np.asarray(y)
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    cum = np.cumsum(ys) / max(ys.sum(), 1)
    idx = int(np.searchsorted(cum, target))
    idx = min(idx, len(ps) - 1)
    return float(ps[idx])


def bootstrap_ci(y: np.ndarray, p: np.ndarray, thr: float, idx: np.ndarray) -> dict:
    """95% percentile intervals for AUC, precision, recall and F1."""
    vals = {"auc": [], "precision": [], "recall": [], "f1": []}
    for b in idx:
        yb, pb = y[b], p[b]
        vals["auc"].append(fast_auc(yb, pb))
        m = threshold_metrics(yb, pb >= thr)
        for k in ("precision", "recall", "f1"):
            vals[k].append(m[k])
    out = {}
    for k, v in vals.items():
        v = np.asarray(v, float)
        out[f"{k}_lo"] = float(np.nanpercentile(v, 2.5))
        out[f"{k}_hi"] = float(np.nanpercentile(v, 97.5))
    return out


# --------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------
def run_cutoff(table: pd.DataFrame, sets: dict[str, list[str]], cutoff: int, cfg: dict,
               logger=None) -> dict:
    """Train/evaluate every model x feature set at one cutoff week."""
    ed = cfg["early_detection"]
    seed = int(cfg["project"]["seed"])
    train = table[table["split"] == "train"].reset_index(drop=True)
    test = table[table["split"] == "test"].reset_index(drop=True)
    ytr, yte = train["label"].to_numpy(), test["label"].to_numpy()
    rng = np.random.default_rng(seed + cutoff)
    boot_idx = rng.integers(0, len(test), size=(int(ed["bootstrap"]), len(test)))
    cv = StratifiedKFold(int(ed["oof_folds"]), shuffle=True, random_state=seed)

    metrics, preds, rocs, importances, fitted = [], [], [], [], {}
    for model_name in ed["models"]:
        for fs in ed["feature_sets"]:
            cols = sets[fs]
            model = make_model(model_name, cfg, seed)
            oof = cross_val_predict(model, train[cols], ytr, cv=cv, method="predict_proba")[:, 1]
            thr = threshold_for_recall(ytr, oof, float(ed["target_recall"]))
            thr_hi = threshold_for_recall(ytr, oof, float(ed["priority_recall"]))
            model.fit(train[cols], ytr)
            p = model.predict_proba(test[cols])[:, 1]
            m = threshold_metrics(yte, p >= thr)
            row = {"cutoff_week": cutoff, "model": model_name, "feature_set": fs,
                   "n_train": len(train), "n_test": len(test),
                   "test_unsuccessful_rate": float(yte.mean()),
                   "auc": fast_auc(yte, p), "pr_auc": pr_auc(yte, p),
                   "threshold": thr, "threshold_priority": thr_hi,
                   "train_oof_auc": fast_auc(ytr, oof), **m}
            row.update(bootstrap_ci(yte, p, thr, boot_idx))
            metrics.append(row)
            preds.append(pd.DataFrame({
                "case_id": test["case_id"], "cutoff_week": cutoff, "model": model_name,
                "feature_set": fs, "prob": p, "flag": (p >= thr).astype(int),
                "label": yte}))
            fpr, tpr, _ = roc_curve(yte, p)
            keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).astype(int))
            rocs.append(pd.DataFrame({"cutoff_week": cutoff, "model": model_name,
                                      "feature_set": fs, "fpr": fpr[keep], "tpr": tpr[keep]}))
            if model_name == "logistic_regression":
                coef = model.named_steps["clf"].coef_[0]
                imp = pd.DataFrame({"feature": cols, "importance": coef,
                                    "kind": "standardised coefficient"})
            else:
                imp = pd.DataFrame({"feature": cols, "importance": model.feature_importances_,
                                    "kind": "impurity importance"})
            imp["cutoff_week"], imp["model"], imp["feature_set"] = cutoff, model_name, fs
            importances.append(imp)
            fitted[(model_name, fs)] = {"model": model, "columns": cols,
                                        "threshold": thr, "threshold_priority": thr_hi}
            if logger:
                logger.info("  week %d | %-19s | %-16s | AUC %.3f | recall %.3f",
                            cutoff, model_name, fs, row["auc"], row["recall"])

    preds_df = pd.concat(preds, ignore_index=True)
    comps = paired_comparisons(preds_df, boot_idx, cutoff)
    return {"metrics": pd.DataFrame(metrics), "predictions": preds_df,
            "roc": pd.concat(rocs, ignore_index=True),
            "importance": pd.concat(importances, ignore_index=True),
            "comparisons": comps, "fitted": fitted}


def paired_comparisons(preds: pd.DataFrame, boot_idx: np.ndarray, cutoff: int) -> pd.DataFrame:
    """Paired bootstrap of AUC and recall differences vs the baseline set."""
    rows = []
    for model_name, g in preds.groupby("model"):
        base = g[g["feature_set"] == "baseline"].sort_values("case_id")
        y = base["label"].to_numpy()
        pb, fb = base["prob"].to_numpy(), base["flag"].to_numpy()
        for fs, h in g.groupby("feature_set"):
            if fs == "baseline":
                continue
            h = h.sort_values("case_id")
            ph, fh = h["prob"].to_numpy(), h["flag"].to_numpy()
            d_auc, d_rec = [], []
            for b in boot_idx:
                d_auc.append(fast_auc(y[b], ph[b]) - fast_auc(y[b], pb[b]))
                pos = y[b] == 1
                d_rec.append(fh[b][pos].mean() - fb[b][pos].mean() if pos.any() else np.nan)
            d_auc, d_rec = np.asarray(d_auc), np.asarray(d_rec)
            rows.append({
                "cutoff_week": cutoff, "model": model_name, "feature_set": fs,
                "delta_auc": fast_auc(y, ph) - fast_auc(y, pb),
                "delta_auc_lo": float(np.nanpercentile(d_auc, 2.5)),
                "delta_auc_hi": float(np.nanpercentile(d_auc, 97.5)),
                "p_boot_auc": float(np.mean(d_auc <= 0)),
                "delta_recall": float(fh[y == 1].mean() - fb[y == 1].mean()),
                "delta_recall_lo": float(np.nanpercentile(d_rec, 2.5)),
                "delta_recall_hi": float(np.nanpercentile(d_rec, 97.5)),
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Fairness (slicing analysis)
# --------------------------------------------------------------------------
def subgroup_metrics(preds: pd.DataFrame, attrs: pd.DataFrame, attributes: list[str],
                     min_n: int) -> pd.DataFrame:
    df = preds.merge(attrs[["case_id"] + attributes], on="case_id", how="left")
    rows = []
    keys = ["cutoff_week", "model", "feature_set"]
    for key, g in df.groupby(keys):
        for attr in attributes:
            for grp, h in g.groupby(attr):
                y, p, f = h["label"].to_numpy(), h["prob"].to_numpy(), h["flag"].to_numpy()
                m = threshold_metrics(y, f)
                rows.append({**dict(zip(keys, key)), "attribute": attr, "group": str(grp),
                             "n": len(h), "base_rate": float(y.mean()),
                             "auc": fast_auc(y, p), "recall": m["recall"], "fpr": m["fpr"],
                             "precision": m["precision"], "flag_rate": m["flag_rate"],
                             "reliable": len(h) >= min_n})
    return pd.DataFrame(rows)


def disparity_summary(sub: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    rows = []
    keys = ["cutoff_week", "model", "feature_set", "attribute"]
    for key, g in sub[sub["reliable"]].groupby(keys):
        if len(g) < 2:
            continue
        rec = g["recall"].dropna()
        ratio = float(rec.min() / rec.max()) if len(rec) and rec.max() > 0 else float("nan")
        fpr = g["fpr"].dropna()
        auc = g["auc"].dropna()
        worst = g.loc[g["recall"].idxmin(), "group"] if g["recall"].notna().any() else ""
        rows.append({**dict(zip(keys, key)), "groups": len(g),
                     "recall_ratio": ratio,
                     "fpr_gap": float(fpr.max() - fpr.min()) if len(fpr) else float("nan"),
                     "auc_gap": float(auc.max() - auc.min()) if len(auc) else float("nan"),
                     "lowest_recall_group": worst,
                     "status": "Within tolerance" if (not np.isnan(ratio) and ratio >= tolerance)
                     else "Review"})
    return pd.DataFrame(rows)
