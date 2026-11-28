"""RQ1: learning pathways discovered with process mining."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui

s = ui.require_artifacts()
m = s.manifest()
hmm = s.hmm()

ui.header(
    "Learning pathways of successful and unsuccessful learners",
    "Process discovery on the day-level event log shows how learners move between course "
    "activities. Comparing learners who passed with those who failed or withdrew shows where "
    "their pathways diverge.", rq="RQ1")

dfg = s.table("dfg")
module = st.selectbox("Module", sorted(dfg["module"].unique()))

tabs = st.tabs(["Process maps", "Discovered models", "Variants", "Conformance",
                "Differences", "Recurring motifs", "Maps by engagement state"])

# ------------------------------------------------------------ maps
with tabs[0]:
    c1, c2 = st.columns([2, 1])
    thr = c1.slider("Show transitions used by at least this share of learners", 0.0, 1.0, 0.5, 0.05,
                    help="Filtering infrequent transitions keeps maps readable (avoids "
                         "'spaghetti' models).")
    c2.markdown(f"Event ordering within a day: **{m['tie_breaking']}** rule "
                "(see Data and method for the sensitivity analysis).")
    a, b = st.columns(2)
    for col, grp in zip((a, b), ("Successful", "Unsuccessful")):
        e = dfg[(dfg["module"] == module) & (dfg["group"] == grp)]
        with col:
            ui.show(ui.dfg_figure(e, ui.GROUP_COLORS[grp],
                                  f"{grp} learners ({'Pass/Distinction' if grp == 'Successful' else 'Fail/Withdrawn'})",
                                  min_share=thr))
    st.caption("Node size reflects how often an activity is followed by another; line width "
               "reflects transition frequency. Hover lines for counts and learner shares.")

# ------------------------------------------------------------ models
with tabs[1]:
    models = s.process_models()
    if not models:
        ui.note("Inductive Miner models are produced when PM4Py is installed "
                "(<code>pip install pm4py</code>). The DFG-based analyses on the other tabs do "
                "not need it.", "caution")
    else:
        st.markdown("Inductive Miner (infrequent variant, noise threshold from the configuration) "
                    "on a seeded sample of learners per group, converted to Petri nets.")
        a, b = st.columns(2)
        for col, grp in zip((a, b), ("Successful", "Unsuccessful")):
            mm = models.get(f"{module}|{grp}")
            with col:
                if mm:
                    ui.show(ui.petri_figure(mm["graph"], ui.GROUP_COLORS[grp],
                                            f"{grp} ({mm['n_cases']} learners)"))
                    with st.expander("Process tree notation"):
                        st.code(mm["tree"], language="text")
                else:
                    st.info("No model available for this group.")

# ------------------------------------------------------------ variants
with tabs[2]:
    v = s.table("variants")
    v = v[v["module"] == module].copy()
    st.markdown("The most common **early pathways**: the first steps of each learner's "
                "activity sequence, with consecutive repeats merged.")
    v["unsuccessful_rate"] = v["unsuccessful_rate"].astype(float)
    fig = px.bar(v.sort_values("n_learners"), x="n_learners", y="variant", orientation="h",
                 color="unsuccessful_rate", color_continuous_scale=[ui.SUCCESS, "#E7E1C7", ui.CONCERN],
                 range_color=[0, 1], labels={"n_learners": "Learners", "variant": "",
                                             "unsuccessful_rate": "Fail/withdraw rate"})
    fig.update_layout(yaxis=dict(tickfont=dict(size=10)))
    ui.show(ui.style(fig, 520, legend=False))

# ------------------------------------------------------------ conformance
with tabs[3]:
    conf = s.table("conformance")
    c = conf[conf["module"] == module]
    st.markdown("How well does each group's behaviour fit the model of each group? A model "
                "built from successful learners that fits unsuccessful learners poorly "
                "indicates genuinely different pathways.")
    metric_opts = {"stochastic_conformance": "Stochastic conformance (1 - total variation)",
                   "dfg_fitness": "Core-pathway fitness (DFG)"}
    if "token_fitness" in c.columns and c["token_fitness"].notna().any():
        metric_opts["token_fitness"] = "Token-replay fitness (PM4Py)"
        metric_opts["token_precision"] = "Token-replay precision (PM4Py)"
    met = st.radio("Measure", list(metric_opts), format_func=metric_opts.get, horizontal=True)
    piv = c.pivot(index="model_group", columns="log_group", values=met)
    fig = go.Figure(go.Heatmap(z=piv.values, x=[f"{x} learners' behaviour" for x in piv.columns],
                               y=[f"Model of {y} learners" for y in piv.index],
                               colorscale=[[0, "#F3EBDD"], [1, ui.SUCCESS]],
                               text=piv.round(3).values, texttemplate="%{text}",
                               hovertemplate="%{y}<br>%{x}<br>%{z:.3f}<extra></extra>"))
    ui.show(ui.style(fig, 300, legend=False))

    it = s.table("intended")
    it = it[it["module"] == module]
    st.markdown("#### Conformance with the intended course structure")
    if len(it) and bool(it["usable"].iloc[0]):
        r = it.iloc[0]
        st.markdown(f"Reconstructed from planned weeks of {r['planned_site_coverage']:.0%} of VLE "
                    f"sites and assessment dates ({r['presentation']}).")
        st.markdown(f"<div class='pl-path'>{r['intended_trace']}</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.metric("Successful learners: steps consistent with design", f"{r['fitness_successful']:.0%}")
        c2.metric("Unsuccessful learners: steps consistent with design", f"{r['fitness_unsuccessful']:.0%}")
        ui.note("Repeating an activity counts as consistent with the design. Learners who do "
                "less can appear more 'conformant' because they make fewer unplanned moves, so "
                "read this together with the activity volumes.", "caution")
    else:
        st.info("Too few VLE sites have planned weeks in this module to reconstruct the intended "
                "structure; conformance uses the successful learners' pathway instead.")

# ------------------------------------------------------------ differences
with tabs[4]:
    prof = s.table("activity_profile")
    p = prof[prof["module"] == module]
    fig = px.bar(p, x="activity", y="events_per_learner", color="group", barmode="group",
                 color_discrete_map=ui.GROUP_COLORS,
                 labels={"events_per_learner": "Events per learner", "activity": ""},
                 title="How much each activity is used")
    ui.show(ui.style(fig, 360))
    d = dfg[dfg["module"] == module].pivot_table(index=["source", "target"], columns="group",
                                                  values="case_share", fill_value=0)
    if {"Successful", "Unsuccessful"} <= set(d.columns):
        d["difference"] = d["Successful"] - d["Unsuccessful"]
        d = d.reset_index()
        d["transition"] = d["source"] + " to " + d["target"]
        top = pd.concat([d.nlargest(8, "difference"), d.nsmallest(5, "difference")])
        top = top.drop_duplicates("transition").sort_values("difference")
        top["direction"] = top["difference"].map(
            lambda x: "More common when successful" if x > 0 else "More common when unsuccessful")
        fig = px.bar(top, x="difference", y="transition", orientation="h", color="direction",
                     color_discrete_map={"More common when successful": ui.SUCCESS,
                                         "More common when unsuccessful": ui.CONCERN},
                     labels={"difference": "Share of successful minus share of unsuccessful learners",
                             "transition": ""},
                     title="Transitions that most distinguish the groups")
        ui.show(ui.style(fig, 440))

# ------------------------------------------------------------ motifs
with tabs[5]:
    mo = s.table("activity_motifs")
    st.markdown("Three-step activity motifs ranked by **lift**: the fail/withdraw rate among "
                "learners showing the motif divided by the rate expected from their modules. "
                "Lift above 1 marks a candidate *ineffective pathway*.")
    st.dataframe(mo.head(30), hide_index=True, use_container_width=True,
                 column_config={
                     "motif": "Motif", "n_learners": st.column_config.NumberColumn("Learners", format="%d"),
                     "unsuccessful_rate": st.column_config.ProgressColumn("Fail/withdraw rate", min_value=0, max_value=1, format="%.2f"),
                     "expected_rate": st.column_config.NumberColumn("Expected rate", format="%.2f"),
                     "lift": st.column_config.NumberColumn("Lift", format="%.2f")})

# ------------------------------------------------------------ state maps
with tabs[6]:
    sd = s.table("state_dfg")
    short = hmm["short_labels"]
    st.markdown("The event log annotated with the decoded HMM state of each week: what learners "
                "actually do while in each engagement pattern.")
    state = st.select_slider("Engagement state", options=list(range(len(short))),
                             format_func=lambda j: f"S{j + 1} {short[j]}")
    e = sd[(sd["code_module"] == module) & (sd["state"] == state)]
    ui.show(ui.dfg_figure(e, ui.state_colors(len(short))[state],
                          f"Pathway while in S{state + 1} {short[state]}", min_share=0.3))
    mix = s.table("state_mix")
    mx = mix[mix["code_module"] == module].copy()
    mx["state_name"] = mx["state"].map(lambda j: f"S{j + 1} {short[j]}")
    fig = px.bar(mx, x="state_name", y="share", color="activity", barmode="stack",
                 labels={"share": "Share of events", "state_name": ""},
                 title="Activity mix within each engagement state",
                 color_discrete_sequence=["#0E6E66", "#86B5A3", "#3F948A", "#CFC08A", "#E0A35E",
                                          "#C46A2E", "#7A8C87", "#1D2B36", "#B5651D"])
    ui.show(ui.style(fig, 360))
