"""Shared UI: theme, layout helpers, and chart builders for the dashboard."""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pathways.artifacts import ArtifactStore  # noqa: E402

# ---------------------------------------------------------------- tokens --
INK = "#1D2B36"
MUTED = "#5E6E6A"
PAPER = "#F5F7F6"
PANEL = "#FFFFFF"
RULE = "#D8DFDC"
SUCCESS = "#0E6E66"      # the pathway: learners who pass
CONCERN = "#B5651D"      # the detour: learners who fail or withdraw
GROUP_COLORS = {"Successful": SUCCESS, "Unsuccessful": CONCERN}
# engagement ramp: deep teal (intensive) -> burnt sienna (minimal)
_RAMP = ["#0B4F4A", "#0E6E66", "#3F948A", "#86B5A3", "#CFC08A", "#E0A35E", "#C46A2E", "#8A3B1C"]
FONT_BODY = "'Public Sans', 'Segoe UI', system-ui, -apple-system, sans-serif"
FONT_HEAD = "'Newsreader', 'Georgia', 'Times New Roman', serif"

LEVEL_COLORS = {"Priority contact": "#9A4A17", "Check in": "#C9892F",
                "No action indicated": "#7A8C87"}


def state_colors(k: int) -> list[str]:
    if k <= 1:
        return [_RAMP[1]]
    idx = np.round(np.linspace(0, len(_RAMP) - 1, k)).astype(int)
    return [_RAMP[i] for i in idx]


CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Public+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea {{
  font-family: {FONT_BODY};
}}
h1, h2, h3 {{ font-family: {FONT_HEAD}; color: {INK}; letter-spacing: -0.01em; }}
h1 {{ font-weight: 600; font-size: 2.35rem; line-height: 1.15; margin-bottom: 0.2rem; }}
h2 {{ font-weight: 600; font-size: 1.55rem; }}
h3 {{ font-weight: 500; font-size: 1.2rem; }}
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
.pl-lede {{ color: {MUTED}; font-size: 1.05rem; max-width: 72ch; margin: 0 0 1.2rem 0; }}
.pl-rq {{ display: inline-block; border: 1px solid {SUCCESS}; color: {SUCCESS};
  border-radius: 3px; padding: 1px 8px; font-size: 0.8rem; font-weight: 600; margin-bottom: 0.4rem; }}
.pl-note {{ border-left: 3px solid {SUCCESS}; background: #EAF2F0; padding: 0.7rem 1rem;
  border-radius: 0 4px 4px 0; color: {INK}; font-size: 0.93rem; margin: 0.4rem 0 1rem 0; }}
.pl-caution {{ border-left: 3px solid {CONCERN}; background: #FBF1E7; padding: 0.7rem 1rem;
  border-radius: 0 4px 4px 0; color: {INK}; font-size: 0.93rem; margin: 0.4rem 0 1rem 0; }}
.pl-strip {{ display: flex; gap: 3px; align-items: flex-end; margin: 0.3rem 0 0.2rem 0; flex-wrap: wrap; }}
.pl-strip .wk {{ width: 26px; height: 26px; border-radius: 3px; position: relative; }}
.pl-strip .wk span {{ position: absolute; bottom: -17px; left: 0; right: 0; text-align: center;
  font-size: 0.66rem; color: {MUTED}; }}
.pl-strip-gap {{ height: 18px; }}
.pl-legend {{ display: flex; flex-wrap: wrap; gap: 0.9rem; font-size: 0.82rem; color: {INK}; margin: 0.2rem 0 0.6rem 0; }}
.pl-legend i {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px;
  margin-right: 5px; vertical-align: -1px; }}
.pl-level {{ display: inline-block; padding: 2px 10px; border-radius: 12px; color: white;
  font-size: 0.82rem; font-weight: 600; }}
.pl-reason {{ padding: 0.55rem 0 0.55rem 0; border-bottom: 1px solid {RULE}; }}
.pl-reason:last-child {{ border-bottom: none; }}
.pl-path {{ font-family: {FONT_BODY}; font-size: 0.9rem; color: {INK}; }}
.pl-steps {{ counter-reset: step; list-style: none; padding-left: 0; }}
.pl-steps li {{ counter-increment: step; margin: 0 0 0.55rem 0; padding-left: 2rem; position: relative; }}
.pl-steps li::before {{ content: counter(step); position: absolute; left: 0; top: 0;
  width: 1.4rem; height: 1.4rem; border-radius: 50%; background: {SUCCESS}; color: white;
  font-size: 0.78rem; font-weight: 700; text-align: center; line-height: 1.4rem; }}
[data-testid="stMetricValue"] {{ font-family: {FONT_HEAD}; font-weight: 600; }}
[data-testid="stSidebarNav"] span {{ font-size: 0.95rem; }}
:focus-visible {{ outline: 2px solid {SUCCESS} !important; outline-offset: 2px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def store() -> ArtifactStore:
    return ArtifactStore(ROOT / "artifacts")


def require_artifacts() -> ArtifactStore:
    s = store()
    if not s.ready():
        st.title("No analysis results yet")
        st.markdown(
            "<p class='pl-lede'>The dashboard reads results produced by the analysis pipeline. "
            "Run the pipeline once, then refresh this page.</p>", unsafe_allow_html=True)
        st.code("python run_pipeline.py", language="bash")
        st.markdown("Place the seven data CSV files in `data/raw/` first to analyse the real "
                    "dataset. Without them, the pipeline uses synthetic demonstration data.")
        st.stop()
    return s


def header(title: str, lede: str, rq: str | None = None) -> None:
    if rq:
        st.markdown(f"<span class='pl-rq'>{rq}</span>", unsafe_allow_html=True)
    st.title(title)
    st.markdown(f"<p class='pl-lede'>{lede}</p>", unsafe_allow_html=True)


def note(text: str, kind: str = "note") -> None:
    cls = "pl-caution" if kind == "caution" else "pl-note"
    st.markdown(f"<div class='{cls}'>{text}</div>", unsafe_allow_html=True)


def pseudonym(case_id: str) -> str:
    """Stable display code so raw student identifiers are not shown."""
    return "L-" + hashlib.sha1(str(case_id).encode()).hexdigest()[:6].upper()


def level_badge(level: str) -> str:
    return (f"<span class='pl-level' style='background:{LEVEL_COLORS.get(level, MUTED)}'>"
            f"{level}</span>")


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Public Sans, Segoe UI, sans-serif", color=INK, size=13),
        title_font=dict(family="Newsreader, Georgia, serif", size=17, color=INK),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font_family="Public Sans, Segoe UI, sans-serif"),
    )
    fig.update_xaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    fig.update_yaxes(gridcolor=RULE, zerolinecolor=RULE, linecolor=RULE)
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


# ------------------------------------------------------- pathway strip ----
def state_legend(short: list[str]) -> str:
    cols = state_colors(len(short))
    items = "".join(f"<span><i style='background:{c}'></i>S{i + 1} {s}</span>"
                    for i, (c, s) in enumerate(zip(cols, short)))
    return f"<div class='pl-legend'>{items}</div>"


def pathway_strip(states: list[int], short: list[str], label_every: int = 2) -> str:
    cols = state_colors(len(short))
    tiles = []
    for w, s in enumerate(states):
        if s is None or (isinstance(s, float) and math.isnan(s)) or int(s) < 0:
            c, name = RULE, "no data"
        else:
            c, name = cols[int(s)], short[int(s)]
        lab = f"<span>{w}</span>" if w % label_every == 0 else ""
        tiles.append(f"<div class='wk' title='Week {w}: {name}' style='background:{c}'>{lab}</div>")
    return f"<div class='pl-strip'>{''.join(tiles)}</div><div class='pl-strip-gap'></div>"


# ------------------------------------------------------------ DFG plot ----
_CANON = ["Homepage", "Content", "Forum", "Collaboration", "Quiz", "Other",
          "Submit CMA", "Submit TMA", "Submit Exam"]


def _node_positions(nodes: list[str]) -> dict[str, tuple[float, float]]:
    acts = [n for n in _CANON if n in nodes] + sorted(
        n for n in nodes if n not in _CANON and n not in ("Start", "End"))
    pos = {}
    n = len(acts)
    for i, a in enumerate(acts):
        ang = math.pi / 2 - 2 * math.pi * i / max(n, 1)
        pos[a] = (1.15 * math.cos(ang), math.sin(ang))
    pos["Start"] = (-1.9, 0.0)
    pos["End"] = (1.9, 0.0)
    return pos


def _bezier(p0, p2, bend=0.18, n=24):
    (x0, y0), (x2, y2) = p0, p2
    mx, my = (x0 + x2) / 2, (y0 + y2) / 2
    dx, dy = x2 - x0, y2 - y0
    d = math.hypot(dx, dy) or 1.0
    cx, cy = mx - dy / d * bend * d, my + dx / d * bend * d
    t = np.linspace(0, 1, n)
    xs = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x2
    ys = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y2
    return xs, ys


def dfg_figure(edges: pd.DataFrame, color: str, title: str, min_share: float = 0.1,
               weight: str = "case_share", height: int = 460) -> go.Figure:
    e = edges[edges[weight] >= min_share] if weight == "case_share" else edges
    if weight != "case_share":
        tot = edges["count"].sum() or 1
        e = edges[edges["count"] / tot >= min_share / 10]
    fig = go.Figure()
    if e.empty:
        fig.add_annotation(text="No transitions above the threshold", showarrow=False)
        return style(fig, height, legend=False)
    nodes = sorted(set(e["source"]) | set(e["target"]))
    pos = _node_positions(nodes)
    wmax = e["count"].max()
    for _, r in e.iterrows():
        s, t = r["source"], r["target"]
        if s not in pos or t not in pos:
            continue
        width = 0.8 + 7 * (r["count"] / wmax) ** 0.6
        if s == t:
            x, y = pos[s]
            ang = np.linspace(0, 2 * math.pi, 30)
            ox, oy = (x * 0.13, y * 0.13)
            xs, ys = x + ox + 0.11 * np.cos(ang), y + oy + 0.11 * np.sin(ang)
        else:
            xs, ys = _bezier(pos[s], pos[t])
            # shorten so arrows stop at node edge
            keep = (np.hypot(xs - pos[t][0], ys - pos[t][1]) > 0.13) & (
                np.hypot(xs - pos[s][0], ys - pos[s][1]) > 0.1)
            xs, ys = xs[keep], ys[keep]
            if len(xs) < 2:
                continue
            fig.add_annotation(x=xs[-1], y=ys[-1], ax=xs[-2], ay=ys[-2], xref="x", yref="y",
                               axref="x", ayref="y", showarrow=True, arrowhead=2,
                               arrowsize=1.0, arrowwidth=max(1.0, width * 0.55),
                               arrowcolor=color, opacity=0.85)
        hover = (f"{s} to {t}<br>{int(r['count']):,} transitions"
                 f"<br>{r['case_share']:.0%} of learners")
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width),
                                 opacity=0.55, hoverinfo="text", text=hover, showlegend=False))
        mid = len(xs) // 2
        fig.add_trace(go.Scatter(x=[xs[mid]], y=[ys[mid]], mode="markers",
                                 marker=dict(size=10, color="rgba(0,0,0,0)"),
                                 hoverinfo="text", text=hover, showlegend=False))
    freq = e.groupby("source")["count"].sum().reindex(nodes).fillna(
        e.groupby("target")["count"].sum().reindex(nodes)).fillna(1)
    sizes = 26 + 26 * (freq / freq.max()) ** 0.5
    xs = [pos[n][0] for n in nodes]
    ys = [pos[n][1] for n in nodes]
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text", text=nodes, textposition="middle center",
        textfont=dict(size=11, color="white"),
        marker=dict(size=sizes, color=[INK if n in ("Start", "End") else color for n in nodes],
                    line=dict(color="white", width=2)),
        hovertext=[f"{n}: {int(f):,} outgoing transitions" for n, f in zip(nodes, freq)],
        hoverinfo="text", showlegend=False))
    fig.update_xaxes(visible=False, range=[-2.3, 2.3])
    fig.update_yaxes(visible=False, range=[-1.35, 1.35], scaleanchor="x", scaleratio=1)
    fig.update_layout(title=title)
    return style(fig, height, legend=False)


# ------------------------------------------------------ Petri net plot ----
def petri_figure(graph: dict, color: str, title: str, height: int = 420) -> go.Figure:
    nodes = {n["id"]: n for n in graph["nodes"]}
    out: dict[str, list[str]] = {}
    for e in graph["edges"]:
        out.setdefault(e["source"], []).append(e["target"])
    level = {}
    frontier = [n for n, v in nodes.items() if v["kind"] == "source"] or list(nodes)[:1]
    for f in frontier:
        level[f] = 0
    while frontier:
        nxt = []
        for f in frontier:
            for t in out.get(f, []):
                if t not in level:
                    level[t] = level[f] + 1
                    nxt.append(t)
        frontier = nxt
    maxl = max(level.values(), default=0)
    for n in nodes:
        level.setdefault(n, maxl + 1)
    by_level: dict[int, list[str]] = {}
    for n, l in level.items():
        by_level.setdefault(l, []).append(n)
    pos = {}
    for l, ns in by_level.items():
        for i, n in enumerate(sorted(ns)):
            pos[n] = (l, (i - (len(ns) - 1) / 2) * 1.0)
    fig = go.Figure()
    for e in graph["edges"]:
        (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1, arrowwidth=1.1,
                           arrowcolor=MUTED, standoff=9, startstandoff=7)
    for kind, symbol, size, col in [("place", "circle", 14, PANEL), ("source", "circle", 16, SUCCESS),
                                    ("sink", "circle", 16, INK), ("transition", "square", 22, color),
                                    ("silent", "square", 10, INK)]:
        ids = [n for n, v in nodes.items() if v["kind"] == kind]
        if not ids:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[i][0] for i in ids], y=[pos[i][1] for i in ids],
            mode="markers+text" if kind == "transition" else "markers",
            text=[nodes[i]["label"] for i in ids], textposition="top center",
            textfont=dict(size=10, color=INK),
            marker=dict(symbol=symbol, size=size, color=col, line=dict(color=INK, width=1)),
            hovertext=[nodes[i]["label"] or kind for i in ids], hoverinfo="text",
            name={"place": "Place", "source": "Start place", "sink": "End place",
                  "transition": "Activity", "silent": "Silent step"}[kind]))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(title=title)
    return style(fig, height)


def sidebar_status(s: ArtifactStore) -> None:
    if not s.ready():
        return
    m = s.manifest()
    with st.sidebar:
        st.markdown("---")
        src = m["data_source"]
        if src.startswith("Demonstration"):
            st.markdown(f"<div class='pl-caution' style='font-size:0.82rem'>Data: <b>{src}</b>. "
                        "No real learners; figures are not research findings.</div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='pl-note' style='font-size:0.82rem'>Data: <b>{src}</b></div>",
                        unsafe_allow_html=True)
        st.caption(f"Results from {m['created_at'].replace('T', ' ')} "
                   f"(config {m['config_hash']})")
