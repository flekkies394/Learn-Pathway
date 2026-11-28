"""RQ2: latent engagement states and their dynamics (hidden Markov model)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import ui

s = ui.require_artifacts()
hmm = s.hmm()
k, short = hmm["n_states"], hmm["short_labels"]
colors = ui.state_colors(k)
names = [f"S{j + 1} {short[j]}" for j in range(k)]

ui.header(
    "Latent engagement states and how learners move between them",
    "A Gaussian hidden Markov model summarises each learner's weekly activity as a sequence "
    "of a few engagement patterns. The patterns are inferred from clicks, not observed "
    "directly, so their names describe activity, not motivation.", rq="RQ2")

st.markdown(ui.state_legend(short), unsafe_allow_html=True)
tabs = st.tabs(["State profiles", "Model selection", "Transitions", "Over time", "Flows",
                "Trajectories and motifs"])

# --------------------------------------------------------------- profiles
with tabs[0]:
    em = s.table("emissions")
    piv = em.pivot(index="state", columns="feature", values="natural_value")
    fig = go.Figure(go.Heatmap(
        z=np.log1p(piv.values), x=[f"{c} ({'days' if c == 'active_days' else 'clicks'}/week)" for c in piv.columns],
        y=names, text=np.round(piv.values, 1), texttemplate="%{text}",
        colorscale=[[0, "#F5F7F6"], [1, ui.SUCCESS]], showscale=False,
        hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title="Typical week in each state (emission means)")
    ui.show(ui.style(fig, 90 + 46 * k, legend=False))
    for st_info, c in zip(hmm["states"], colors):
        low = " (counted as low engagement)" if st_info["state"] in hmm["low_states"] else ""
        st.markdown(f"<span style='color:{c};font-weight:700'>S{st_info['state'] + 1} "
                    f"{st_info['label']}</span>{low}: {st_info['description']}",
                    unsafe_allow_html=True)
    ui.note("Labels are generated from the emission profiles and describe observed activity. "
            "Calling a state 'disengaged' would impose a psychological meaning the data cannot "
            "fully support (Fan et al., 2022).", "caution")

# --------------------------------------------------------------- selection
with tabs[1]:
    sel = s.table("hmm_selection")
    fig = go.Figure()
    fig.add_scatter(x=sel["n_states"], y=sel["bic"], mode="lines+markers", name="BIC",
                    line=dict(color=ui.SUCCESS, width=2))
    fig.add_scatter(x=sel["n_states"], y=sel["aic"], mode="lines+markers", name="AIC",
                    line=dict(color=ui.MUTED, width=1, dash="dot"))
    ch = sel[sel["chosen"]]
    fig.add_scatter(x=ch["n_states"], y=ch["bic"], mode="markers", name="Chosen",
                    marker=dict(size=16, color=ui.CONCERN, symbol="diamond"))
    fig.update_layout(xaxis_title="Number of hidden states (K)", yaxis_title="Information criterion",
                      title="Model selection over K")
    ui.show(ui.style(fig, 360))
    st.markdown(f"Selection rule: **{hmm['selection_rule']}**. Each K was fitted from several "
                f"random starts and the best solution kept (backend: {hmm['backend']}; "
                f"{hmm['n_train_sequences']:,} training sequences from the 2013 presentations).")
    st.dataframe(sel, hide_index=True, use_container_width=True)

# --------------------------------------------------------------- transitions
with tabs[2]:
    A = np.array(hmm["params"]["transmat"])
    fig = go.Figure(go.Heatmap(z=A, x=names, y=names, text=np.round(A, 2), texttemplate="%{text}",
                               colorscale=[[0, "#F5F7F6"], [1, ui.INK]], showscale=False,
                               hovertemplate="from %{y}<br>to %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="From")
    fig.update_xaxes(title="To")
    fig.update_layout(title="Estimated week-to-week transition probabilities")
    ui.show(ui.style(fig, 120 + 50 * k, legend=False))

    tr = s.table("transitions")
    a, b = st.columns(2)
    for col, grp in zip((a, b), ("Successful", "Unsuccessful")):
        t = tr[tr["group"] == grp].pivot(index="state", columns="to", values="prob")
        t = t.reindex(index=range(k), columns=range(k)).fillna(0)
        f = go.Figure(go.Heatmap(z=t.values, x=[f"S{j + 1}" for j in range(k)],
                                 y=[f"S{j + 1}" for j in range(k)], text=np.round(t.values, 2),
                                 texttemplate="%{text}", showscale=False,
                                 colorscale=[[0, "#F5F7F6"], [1, ui.GROUP_COLORS[grp]]]))
        f.update_yaxes(autorange="reversed", title="From")
        f.update_layout(title=f"Observed transitions: {grp.lower()} learners")
        with col:
            ui.show(ui.style(f, 120 + 42 * k, legend=False))
    st.caption("Observed transitions use each learner's most likely (Viterbi) state path.")

# --------------------------------------------------------------- over time
with tabs[3]:
    dist = s.table("state_distribution")
    mod = st.selectbox("Module", sorted(dist["code_module"].unique()), key="dist_mod")
    a, b = st.columns(2)
    for col, grp in zip((a, b), ("Successful", "Unsuccessful")):
        d = dist[(dist["code_module"] == mod) & (dist["group"] == grp)]
        f = go.Figure()
        for j in range(k):
            dj = d[d["state"] == j].sort_values("week")
            f.add_scatter(x=dj["week"], y=dj["share"], stackgroup="one", mode="lines",
                          line=dict(width=0.4, color=colors[j]), name=names[j])
        f.update_layout(title=f"{grp} learners", xaxis_title="Week", yaxis_title="Share of learners",
                        yaxis_range=[0, 1])
        with col:
            ui.show(ui.style(f, 380, legend=(grp == "Successful")))
    st.caption("Withdrawn learners leave the sequence after withdrawal (end-of-sequence, not "
               "inactivity), so later weeks show learners still registered.")

# --------------------------------------------------------------- flows
with tabs[4]:
    fl = s.table("state_flows")
    if fl.empty:
        st.info("No flow data available.")
    else:
        grp = st.radio("Learners", ["All", "Successful", "Unsuccessful"], horizontal=True)
        f = fl if grp == "All" else fl[fl["label"] == (0 if grp == "Successful" else 1)]
        f = f.groupby(["from_week", "to_week", "from_state", "to_state"])["n"].sum().reset_index()
        weeks = sorted(set(f["from_week"]) | set(f["to_week"]))
        node_index = {(w, j): i for i, (w, j) in enumerate((w, j) for w in weeks for j in range(k))}
        labels = [f"Week {w}: S{j + 1}" for w in weeks for j in range(k)]
        ncol = [colors[j] for w in weeks for j in range(k)]
        xs = [0.01 + 0.98 * weeks.index(w) / max(len(weeks) - 1, 1) for w in weeks for j in range(k)]
        ys = [0.01 + 0.98 * j / max(k - 1, 1) for w in weeks for j in range(k)]
        fig = go.Figure(go.Sankey(
            arrangement="snap",
            node=dict(label=labels, color=ncol, pad=10, thickness=14, x=xs, y=ys),
            link=dict(source=[node_index[(r.from_week, r.from_state)] for r in f.itertuples()],
                      target=[node_index[(r.to_week, r.to_state)] for r in f.itertuples()],
                      value=f["n"].tolist(),
                      color="rgba(29,43,54,0.12)")))
        fig.update_layout(title=f"How learners move between engagement states ({grp.lower()} learners)")
        ui.show(ui.style(fig, 460, legend=False))

# --------------------------------------------------------------- trajectories
with tabs[5]:
    cs = s.table("cluster_summary")
    st.markdown("Learners clustered by the share of time they spent in each state in the early, "
                "middle and late thirds of their sequence.")
    fig = px.bar(cs.sort_values("unsuccessful_rate"), x="unsuccessful_rate", y="trajectory",
                 orientation="h", text="n_learners",
                 labels={"unsuccessful_rate": "Fail/withdraw rate", "trajectory": ""},
                 color="unsuccessful_rate", color_continuous_scale=[ui.SUCCESS, "#E7E1C7", ui.CONCERN],
                 range_color=[0, 1])
    fig.update_traces(texttemplate="%{text} learners", textposition="outside")
    fig.update_layout(xaxis_range=[0, 1.1], coloraxis_showscale=False)
    ui.show(ui.style(fig, 300, legend=False))

    mo = s.table("state_motifs")
    st.markdown("#### State motifs associated with poor outcomes")
    st.markdown("Three consecutive state changes, ranked by lift over the module-adjusted "
                "expected fail/withdraw rate. These are the clearest candidates for "
                "*ineffective pathways* expressed as engagement dynamics.")
    st.dataframe(mo[["motif_named", "motif", "n_learners", "unsuccessful_rate", "expected_rate", "lift"]].head(20),
                 hide_index=True, use_container_width=True,
                 column_config={
                     "motif_named": "Motif", "motif": "States",
                     "n_learners": st.column_config.NumberColumn("Learners", format="%d"),
                     "unsuccessful_rate": st.column_config.ProgressColumn("Fail/withdraw rate", min_value=0, max_value=1, format="%.2f"),
                     "expected_rate": st.column_config.NumberColumn("Expected", format="%.2f"),
                     "lift": st.column_config.NumberColumn("Lift", format="%.2f")})
