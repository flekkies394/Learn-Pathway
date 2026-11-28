"""RQ3: how early can ineffective pathways be detected, and does the hybrid help?"""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui
from pathways.evaluation import MODEL_LABELS
from pathways.features import pretty_name

s = ui.require_artifacts()
m = s.manifest()
met = s.table("metrics")
comp = s.table("comparisons")

ui.header(
    "Early detection: how early, and does the hybrid add value?",
    "Models trained on the 2013 presentations predict fail or withdraw for the 2014 "
    "presentations using only data recorded up to weeks 4, 8 and 12. The clicks-only "
    "baseline is compared with process-mining features, HMM features and both together.",
    rq="RQ3")

FS = {"baseline": "Clicks only (baseline)", "baseline+process": "+ process mining",
      "baseline+hmm": "+ HMM states", "hybrid": "Hybrid (both)"}
FS_COL = {"baseline": ui.MUTED, "baseline+process": "#3F948A", "baseline+hmm": "#E0A35E",
          "hybrid": ui.SUCCESS}

c1, c2 = st.columns([1, 1])
model = c1.radio("Model", list(MODEL_LABELS), format_func=MODEL_LABELS.get, horizontal=True)
week = c2.radio("Cutoff week", m["cutoff_weeks"], horizontal=True, format_func=lambda w: f"Week {w}")
mm = met[met["model"] == model]

# headline
cur = mm[mm["cutoff_week"] == week].set_index("feature_set")
k1, k2, k3, k4 = st.columns(4)
if "hybrid" in cur.index and "baseline" in cur.index:
    k1.metric("Hybrid AUC", f"{cur.loc['hybrid', 'auc']:.3f}",
              delta=f"{cur.loc['hybrid', 'auc'] - cur.loc['baseline', 'auc']:+.3f} vs baseline")
    k2.metric("Recall (fail/withdraw found)", f"{cur.loc['hybrid', 'recall']:.0%}",
              help="Share of learners who later failed or withdrew that were flagged.")
    k3.metric("Precision", f"{cur.loc['hybrid', 'precision']:.0%}",
              help="Share of flagged learners who later failed or withdrew.")
    k4.metric("Learners flagged", f"{cur.loc['hybrid', 'flag_rate']:.0%}")

# AUC by week
fig = go.Figure()
for fs, g in mm.groupby("feature_set"):
    g = g.sort_values("cutoff_week")
    fig.add_scatter(x=g["cutoff_week"], y=g["auc"], mode="lines+markers", name=FS.get(fs, fs),
                    line=dict(color=FS_COL.get(fs, ui.INK), width=3 if fs == "hybrid" else 1.6),
                    error_y=dict(type="data", symmetric=False, array=g["auc_hi"] - g["auc"],
                                 arrayminus=g["auc"] - g["auc_lo"], thickness=1, width=4))
fig.update_layout(title="Discrimination by cutoff week (test year, 95% bootstrap CI)",
                  xaxis=dict(title="Cutoff week", tickvals=m["cutoff_weeks"]), yaxis_title="AUC")
ui.show(ui.style(fig, 380))

tabs = st.tabs(["All metrics", "Hybrid vs baseline", "ROC curves", "What drives the score"])
with tabs[0]:
    show = mm.copy()
    show["feature_set"] = show["feature_set"].map(FS)
    for col in ("auc", "precision", "recall", "f1"):
        show[f"{col} (95% CI)"] = show.apply(
            lambda r, c=col: f"{r[c]:.3f} ({r[c + '_lo']:.3f} to {r[c + '_hi']:.3f})", axis=1)
    st.dataframe(show[["cutoff_week", "feature_set", "auc (95% CI)", "pr_auc", "precision (95% CI)",
                       "recall (95% CI)", "f1 (95% CI)", "flag_rate", "n_train", "n_test"]],
                 hide_index=True, use_container_width=True,
                 column_config={"cutoff_week": "Week", "feature_set": "Features",
                                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.3f"),
                                "flag_rate": st.column_config.NumberColumn("Flagged", format="%.2f")})
    st.caption(f"Threshold set on training-year out-of-fold predictions to reach recall "
               f"of {m.get('target_recall', 0.75):.0%} for the unsuccessful class, then applied unchanged to the test year.")

with tabs[1]:
    c = comp[comp["model"] == model].copy()
    c["label"] = c["feature_set"].map(FS) + ", week " + c["cutoff_week"].astype(str)
    c = c.sort_values(["feature_set", "cutoff_week"])
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=ui.MUTED, dash="dot"))
    fig.add_scatter(x=c["delta_auc"], y=c["label"], mode="markers",
                    marker=dict(size=11, color=[FS_COL[f] for f in c["feature_set"]]),
                    error_x=dict(type="data", symmetric=False, array=c["delta_auc_hi"] - c["delta_auc"],
                                 arrayminus=c["delta_auc"] - c["delta_auc_lo"]),
                    hovertemplate="%{y}<br>change in AUC %{x:+.3f}<extra></extra>")
    fig.update_layout(title="Change in AUC over the clicks-only baseline (paired bootstrap 95% CI)",
                      xaxis_title="Change in AUC")
    ui.show(ui.style(fig, 140 + 34 * len(c), legend=False))
    c["verdict"] = c.apply(lambda r: "Better" if r["delta_auc_lo"] > 0 else
                           ("Worse" if r["delta_auc_hi"] < 0 else "No clear difference"), axis=1)
    st.dataframe(c[["cutoff_week", "feature_set", "delta_auc", "delta_auc_lo", "delta_auc_hi",
                    "p_boot_auc", "delta_recall", "verdict"]], hide_index=True, use_container_width=True,
                 column_config={"cutoff_week": "Week", "feature_set": "Features",
                                "delta_auc": st.column_config.NumberColumn("Change in AUC", format="%+.3f"),
                                "delta_auc_lo": st.column_config.NumberColumn("CI low", format="%+.3f"),
                                "delta_auc_hi": st.column_config.NumberColumn("CI high", format="%+.3f"),
                                "p_boot_auc": st.column_config.NumberColumn("Bootstrap p (no gain)", format="%.3f"),
                                "delta_recall": st.column_config.NumberColumn("Change in recall", format="%+.3f")})
    ui.note("A confidence interval that includes zero means the data do not show a clear "
            "difference. A null result still answers RQ3; the interpretability value of the "
            "hybrid features is assessed separately in the dashboard evaluation.")

with tabs[2]:
    roc = s.table("roc")
    r = roc[(roc["model"] == model) & (roc["cutoff_week"] == week)]
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=ui.RULE, dash="dot"),
                    showlegend=False)
    for fs, g in r.groupby("feature_set"):
        fig.add_scatter(x=g["fpr"], y=g["tpr"], mode="lines", name=FS.get(fs, fs),
                        line=dict(color=FS_COL.get(fs, ui.INK), width=3 if fs == "hybrid" else 1.5))
    fig.update_layout(title=f"ROC curves at week {week}", xaxis_title="False positive rate",
                      yaxis_title="True positive rate (recall)")
    ui.show(ui.style(fig, 420))

with tabs[3]:
    imp = s.table("importance")
    fs = st.radio("Feature set", list(FS), format_func=FS.get, index=3, horizontal=True)
    i = imp[(imp["model"] == model) & (imp["cutoff_week"] == week) & (imp["feature_set"] == fs)].copy()
    i = i[~i["feature"].str.startswith("module_")]
    i["name"] = i["feature"].map(pretty_name)
    i["size"] = i["importance"].abs()
    top = i.nlargest(15, "size").sort_values("size")
    if model == "logistic_regression":
        top["effect"] = top["importance"].map(lambda v: "Raises concern" if v > 0 else "Lowers concern")
        fig = px.bar(top, x="importance", y="name", orientation="h", color="effect",
                     color_discrete_map={"Raises concern": ui.CONCERN, "Lowers concern": ui.SUCCESS},
                     labels={"importance": "Standardised coefficient", "name": ""})
    else:
        fig = px.bar(top, x="importance", y="name", orientation="h",
                     labels={"importance": "Impurity importance", "name": ""},
                     color_discrete_sequence=[ui.SUCCESS])
    fig.update_layout(title=f"Top features ({FS[fs]}, week {week})")
    ui.show(ui.style(fig, 520))
