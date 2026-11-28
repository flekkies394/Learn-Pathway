"""RQ4: usability and usefulness evaluation of the dashboard."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from pathways.usability import (DASHBOARD_CRITERIA, NIELSEN_HEURISTICS, SEVERITY, SUS_ITEMS,
                                USEFULNESS_ITEMS, append_record, mean_ci, read_records,
                                sus_grade, sus_score)

s = ui.require_artifacts()
EVAL = s.evaluation_dir
SUS_PATH, HEUR_PATH = EVAL / "sus_responses.csv", EVAL / "heuristic_evaluation.csv"

ui.header(
    "Usability and usefulness evaluation",
    "Collect System Usability Scale responses and perceived-usefulness ratings from tutors or "
    "academic staff, or carry out the structured heuristic evaluation if recruitment is not "
    "possible. Responses are stored locally in the artifacts folder.", rq="RQ4")

tabs = st.tabs(["Questionnaire", "Heuristic evaluation", "Results"])
SCALE = [1, 2, 3, 4, 5]
SCALE_TXT = {1: "1 Strongly disagree", 2: "2", 3: "3", 4: "4", 5: "5 Strongly agree"}

with tabs[0]:
    ui.note("Use only after ethics approval. Participants should first try the tutor workspace "
            "(support list and learner profile). Do not enter names; use a participant code.")
    with st.form("sus", clear_on_submit=True):
        c1, c2 = st.columns(2)
        code = c1.text_input("Participant code", placeholder="e.g. P07")
        role = c2.selectbox("Role", ["Tutor", "Module lead", "Academic staff", "Learning technologist", "Other"])
        consent = st.checkbox("I have read the participant information and consent to my anonymous "
                              "responses being used in this study. I know I can withdraw.")
        st.markdown("##### System Usability Scale")
        sus = []
        for i, item in enumerate(SUS_ITEMS):
            sus.append(st.radio(f"{i + 1}. {item}", SCALE, index=None, horizontal=True,
                                format_func=SCALE_TXT.get, key=f"sus{i}"))
        st.markdown("##### Usefulness and interpretability")
        use = {}
        for key, item in USEFULNESS_ITEMS:
            use[key] = st.radio(item, SCALE, index=None, horizontal=True,
                                format_func=SCALE_TXT.get, key=f"use_{key}")
        comment = st.text_area("What would make the dashboard more useful for supporting learners?",
                               max_chars=1000)
        if st.form_submit_button("Submit responses", type="primary"):
            if not consent:
                st.error("Consent is required before responses can be saved.")
            elif not code.strip():
                st.error("Enter a participant code so responses can be withdrawn later if requested.")
            elif any(v is None for v in sus):
                st.error("Answer all ten SUS statements; the score is only valid when complete.")
            else:
                score = sus_score(sus)
                rec = {"participant": code.strip(), "role": role, "sus_score": score,
                       **{f"sus_{i + 1}": v for i, v in enumerate(sus)},
                       **{f"use_{k}": v for k, v in use.items()}, "comment": comment}
                append_record(SUS_PATH, rec)
                g = sus_grade(score)
                st.success(f"Saved. SUS score {score:.1f} (grade {g['grade']}, {g['adjective']}).")

with tabs[1]:
    st.markdown("Fallback evaluation (Proposal Section 3.7): rate each heuristic by the worst "
                "usability problem found, using Nielsen's severity scale.")
    with st.form("heuristic", clear_on_submit=True):
        evaluator = st.text_input("Evaluator code", placeholder="e.g. E1")
        rows = []
        st.markdown("##### Nielsen and Molich (1990) heuristics")
        for hid, name in NIELSEN_HEURISTICS:
            c1, c2 = st.columns([1, 2])
            sev = c1.selectbox(f"{hid} {name}", list(SEVERITY), format_func=SEVERITY.get, key=f"h_{hid}")
            nt = c2.text_input("Problem found / evidence", key=f"n_{hid}", label_visibility="visible")
            rows.append((hid, name, "Nielsen and Molich (1990)", sev, nt))
        st.markdown("##### Dashboard design criteria from the literature")
        for hid, name, src in DASHBOARD_CRITERIA:
            c1, c2 = st.columns([1, 2])
            sev = c1.selectbox(f"{hid} {name}", list(SEVERITY), format_func=SEVERITY.get,
                               key=f"h_{hid}", help=src)
            nt = c2.text_input("Problem found / evidence", key=f"n_{hid}")
            rows.append((hid, name, src, sev, nt))
        if st.form_submit_button("Save evaluation", type="primary"):
            if not evaluator.strip():
                st.error("Enter an evaluator code.")
            else:
                for hid, name, src, sev, nt in rows:
                    append_record(HEUR_PATH, {"evaluator": evaluator.strip(), "id": hid,
                                              "heuristic": name, "source": src,
                                              "severity": sev, "note": nt})
                st.success("Heuristic evaluation saved.")

with tabs[2]:
    res = read_records(SUS_PATH)
    if res.empty:
        st.info("No questionnaire responses yet.")
    else:
        mean, lo, hi = mean_ci(res["sus_score"].to_numpy())
        g = sus_grade(mean)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Responses", len(res))
        c2.metric("Mean SUS", f"{mean:.1f}", help="0-100; 68 is the commonly cited average.")
        c3.metric("95% CI", "n/a" if np.isnan(lo) else f"{lo:.1f} to {hi:.1f}")
        c4.metric("Grade", f"{g['grade']} ({g['adjective']})", delta=g["acceptability"],
                  delta_color="normal" if g["acceptability"] == "Acceptable" else "inverse")
        fig = go.Figure()
        fig.add_vrect(x0=0, x1=51.7, fillcolor="#FBF1E7", line_width=0)
        fig.add_vrect(x0=68, x1=100, fillcolor="#EAF2F0", line_width=0)
        fig.add_scatter(x=res["sus_score"], y=res["role"], mode="markers",
                        marker=dict(size=13, color=ui.SUCCESS, line=dict(color="white", width=1)),
                        name="Participant")
        fig.add_vline(x=mean, line=dict(color=ui.INK, width=2), annotation_text="Mean")
        fig.add_vline(x=68, line=dict(color=ui.MUTED, dash="dot"), annotation_text="Average (68)")
        fig.update_layout(xaxis=dict(range=[0, 100], title="SUS score"), title="SUS scores by role")
        ui.show(ui.style(fig, 300, legend=False))

        ucols = [f"use_{k}" for k, _ in USEFULNESS_ITEMS if f"use_{k}" in res.columns]
        if ucols:
            u = pd.DataFrame({"item": [t for k, t in USEFULNESS_ITEMS if f"use_{k}" in res.columns],
                              "mean": [res[c].mean() for c in ucols]})
            fig = go.Figure(go.Bar(x=u["mean"], y=u["item"], orientation="h", marker_color=ui.SUCCESS))
            fig.update_layout(xaxis=dict(range=[1, 5], title="Mean agreement (1-5)"),
                              title="Perceived usefulness and interpretability")
            ui.show(ui.style(fig, 360, legend=False))
        comments = res["comment"].dropna() if "comment" in res else []
        if len(comments):
            with st.expander(f"Open comments ({len(comments)})"):
                for c in comments:
                    if str(c).strip():
                        st.markdown(f"- {c}")
        st.download_button("Download questionnaire data (CSV)", res.to_csv(index=False),
                           "sus_responses.csv", "text/csv")

    he = read_records(HEUR_PATH)
    if not he.empty:
        st.markdown("#### Heuristic evaluation summary")
        summ = he.groupby(["id", "heuristic"]).agg(evaluators=("evaluator", "nunique"),
                                                   mean_severity=("severity", "mean"),
                                                   max_severity=("severity", "max")).reset_index()
        st.dataframe(summ, hide_index=True, use_container_width=True,
                     column_config={"mean_severity": st.column_config.NumberColumn("Mean severity", format="%.1f"),
                                    "max_severity": st.column_config.NumberColumn("Worst severity", format="%d")})
        st.download_button("Download heuristic evaluation (CSV)", he.to_csv(index=False),
                           "heuristic_evaluation.csv", "text/csv")
