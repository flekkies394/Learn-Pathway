"""Data understanding, preparation and reproducibility."""
import json

import plotly.express as px
import streamlit as st

import ui
from pathways.config import load_config

s = ui.require_artifacts()
m = s.manifest()

ui.header(
    "Data and method",
    "How the data tables were validated and transformed into an event log and weekly "
    "sequences, how sensitive the results are to day-level timestamps, and how to "
    "reproduce every result.")

tabs = st.tabs(["Validation", "Cohort", "Event log", "Ordering sensitivity", "Pipeline",
                "Configuration and reproducibility"])

with tabs[0]:
    v = s.table("validation")
    counts = v["status"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Checks passed", int(counts.get("PASS", 0)))
    c2.metric("Warnings", int(counts.get("WARN", 0)))
    c3.metric("Failures", int(counts.get("FAIL", 0)))
    c4.metric("Information", int(counts.get("INFO", 0)))
    st.dataframe(v, hide_index=True, use_container_width=True, height=460,
                 column_config={"table": "Table", "check": "Check", "status": "Status",
                                "detail": st.column_config.TextColumn("Detail", width="large")})

with tabs[1]:
    coh = s.table("cohort")
    tab = coh.groupby(["code_module", "code_presentation", "final_result"]).size().rename("n").reset_index()
    fig = px.bar(tab, x="code_presentation", y="n", color="final_result", facet_col="code_module",
                 facet_col_wrap=4, category_orders={"final_result": ["Distinction", "Pass", "Fail", "Withdrawn"]},
                 color_discrete_map={"Distinction": "#0B4F4A", "Pass": ui.SUCCESS,
                                     "Fail": "#E0A35E", "Withdrawn": ui.CONCERN},
                 labels={"n": "Learners", "code_presentation": ""})
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    ui.show(ui.style(fig, 420))
    c1, c2, c3 = st.columns(3)
    c1.metric("Training enrolments (2013)", f"{m['n_train']:,}")
    c2.metric("Test enrolments (2014)", f"{m['n_test']:,}")
    ex = s.table("exclusions")
    c3.metric("Excluded", int(ex["n_excluded"].sum()) if len(ex) else 0,
              help="; ".join(f"{r.reason}: {r.n_excluded}" for r in ex.itertuples()) if len(ex) else None)
    st.markdown("Learners who unregistered on or before the first day are excluded. For "
                "learners who withdrew later, events and weeks after withdrawal are treated as "
                "the end of the sequence rather than as inactivity, to avoid leaking the outcome.")

with tabs[2]:
    e = m["event_log"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Events", f"{e['n_events']:,}")
    c2.metric("Cases", f"{e['n_cases']:,}")
    c3.metric("Activities", e["n_activities"])
    c4.metric("Median events per learner", f"{e['events_per_case_median']:.0f}")
    st.markdown("Each event is one grouped activity on one day (case = learner on a module "
                "presentation; activity = grouped VLE activity type or an assessment "
                "submission; timestamp = day relative to module start, ordered within the day "
                f"by the **{m['tie_breaking']}** rule).")
    cfg = load_config(m["config_path"]) if m.get("config_path") else load_config()
    groups = [{"Activity": g, "Source activity types": ", ".join(t)} for g, t in cfg["activity_groups"].items()]
    st.dataframe(groups, hide_index=True, use_container_width=True)
    with st.expander("Sample of the event log"):
        st.dataframe(s.table("test_events").head(200), hide_index=True, use_container_width=True)

with tabs[3]:
    sens = s.table("sensitivity")
    st.markdown("The data gives daily click totals, so the order of different activities on the "
                "same day is unknown. The event log is rebuilt with each tie-breaking rule and "
                "compared with the canonical rule.")
    st.dataframe(sens, hide_index=True, use_container_width=True, column_config={
        "rule": "Rule", "n_cases": "Learners sampled", "n_edges": "Core edges",
        "edge_jaccard_vs_canonical": st.column_config.NumberColumn("Edge overlap (Jaccard)", format="%.2f"),
        "edge_frequency_spearman": st.column_config.NumberColumn("Edge frequency rank correlation", format="%.2f"),
        "fitness_gap_successful_minus_unsuccessful": st.column_config.NumberColumn("Conformance gap (succ. minus unsucc.)", format="%.3f"),
        "variants_changed_vs_canonical": st.column_config.NumberColumn("Early variants changed", format="%.2f")})
    ui.note("Read the conformance gap first: if successful learners conform more than "
            "unsuccessful learners under every rule, the RQ1 conclusion does not depend on the "
            "ordering assumption, even when individual edges and variants change. The weekly "
            "HMM sequences do not depend on within-day order at all.")

with tabs[4]:
    t = m.get("timings_seconds", {})
    st.markdown("<ol class='pl-steps'>" + "".join(
        f"<li><b>{k}</b> ({v:.1f}s)</li>" for k, v in t.items()) + "</ol>", unsafe_allow_html=True)
    st.markdown(f"Process models with PM4Py: **{'yes' if m['pm4py_used'] else 'no (DFG measures only)'}**. "
                f"HMM backend: **{m['hmm']['backend']}**.")

with tabs[5]:
    st.markdown("Every result can be regenerated from the code, this configuration and the raw "
                "data files (which are downloaded from the original source, not redistributed).")
    st.code("python run_pipeline.py --config config/config.yaml\npytest -q", language="bash")
    st.json({k: m[k] for k in ("created_at", "version", "config_hash", "data_source",
                               "environment", "hmmlearn_available")})
    with st.expander("Full configuration (config.yaml)"):
        st.code(open(m["config_path"], encoding="utf-8").read(), language="yaml")
    with st.expander("Run manifest"):
        st.code(json.dumps(m, indent=2), language="json")
