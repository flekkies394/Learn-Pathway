"""Chart builders (pure Matplotlib, no GUI code) for the desktop application.

Every function returns a matplotlib.figure.Figure, so charts can be shown
in the window, saved, and tested without a display.
"""
from __future__ import annotations

import math

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Palette: UI UX Pro Max "LMS (Learning Management System)" palette - education teal with
# amber highlights. Text-bearing teal and amber are one shade darker than the skill's
# #0D9488 / #D97706 so that white or body text on them meets WCAG 4.5:1.
INK = "#134E4A"            # skill foreground (9.1:1 on background)
MUTED = "#475569"          # skill muted foreground (7.3:1)
PAPER = "#F0FDFA"          # skill background
SURFACE_MUTED = "#E8F1F4"  # skill muted surface
RULE = "#CFE6E2"           # softened border (skill #5EEAD4 is too loud for dense tables)
RING = "#0D9488"           # skill ring: keyboard focus
SUCCESS = "#0F766E"        # primary teal, 5.5:1 with white
CONCERN = "#B45309"        # amber, 5.0:1 on white
GROUP_COLORS = {"Successful": SUCCESS, "Unsuccessful": CONCERN}
FS_LABEL = {"baseline": "Clicks only (baseline)", "baseline+process": "+ process mining",
            "baseline+hmm": "+ HMM states", "hybrid": "Hybrid (both)"}
FS_COLOR = {"baseline": MUTED, "baseline+process": "#0D9488", "baseline+hmm": "#D97706",
            "hybrid": SUCCESS}
_RAMP = ["#134E4A", "#0F766E", "#0D9488", "#5BB5A6", "#CFC08A", "#E0A35E", "#C46A2E", "#8A3B1C"]
ACT_COLORS = {"Content": "#0F766E", "Quiz": "#D97706", "Forum": "#0D9488", "Homepage": "#5BB5A6",
              "Collaboration": "#CFC08A", "Other": "#7D8C96", "Submit TMA": "#C46A2E",
              "Submit CMA": "#8A3B1C", "Submit Exam": INK}

import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

def _register_fonts() -> None:
    from pathlib import Path
    from matplotlib import font_manager
    for folder in (Path(__file__).resolve().parent / "assets" / "fonts",):
        try:
            for f in folder.glob("*.ttf"):
                font_manager.fontManager.addfont(str(f))
        except Exception:
            pass


_register_fonts()

matplotlib.rcParams.update({
    "font.family": ["Fira Sans", "Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
    "font.size": 9.5, "axes.edgecolor": RULE, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.grid": False,
})


def apply_display_titles(fig) -> None:
    """Give chart titles the display face (Montserrat) used for headings in the app,
    leaving axis labels and data labels in Fira Sans for readability."""
    try:
        from matplotlib import font_manager
        font_manager.findfont("Montserrat", fallback_to_default=False)
    except Exception:
        return
    st = getattr(fig, "_suptitle", None)
    if st is not None and st.get_text():
        st.set_fontfamily("Montserrat")
        st.set_fontweight("semibold")
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_text():
                t.set_fontfamily("Montserrat")
                t.set_fontweight("semibold")


def state_colors(k: int) -> list[str]:
    if k <= 1:
        return [_RAMP[1]]
    return [_RAMP[i] for i in np.round(np.linspace(0, len(_RAMP) - 1, k)).astype(int)]


def _fig(w=7.5, h=4.0) -> Figure:
    fig = Figure(figsize=(w, h), dpi=100)
    fig.set_layout_engine("constrained")
    return fig


def empty(msg: str, w=7, h=3) -> Figure:
    fig = _fig(w, h)
    ax = fig.add_subplot()
    ax.axis("off")
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=MUTED, fontsize=11)
    return fig


# --------------------------------------------------------------------- DFG
_CANON = ["Homepage", "Content", "Forum", "Collaboration", "Quiz", "Other",
          "Submit CMA", "Submit TMA", "Submit Exam"]


def _positions(nodes):
    acts = [n for n in _CANON if n in nodes] + sorted(
        n for n in nodes if n not in _CANON and n not in ("Start", "End"))
    pos = {}
    for i, a in enumerate(acts):
        ang = math.pi / 2 - 2 * math.pi * i / max(len(acts), 1)
        pos[a] = (1.15 * math.cos(ang), math.sin(ang))
    pos["Start"], pos["End"] = (-1.95, 0.0), (1.95, 0.0)
    return pos


def draw_dfg(ax, edges: pd.DataFrame, color: str, title: str, min_share: float = 0.5):
    ax.set_title(title, loc="left")
    ax.axis("off")
    e = edges[edges["case_share"] >= min_share]
    if e.empty:
        ax.text(0.5, 0.5, "No transitions above the threshold", ha="center",
                va="center", transform=ax.transAxes, color=MUTED)
        return
    nodes = sorted(set(e["source"]) | set(e["target"]))
    pos = _positions(nodes)
    wmax = e["count"].max()
    for _, r in e.iterrows():
        s, t = r["source"], r["target"]
        lw = 0.6 + 5.5 * (r["count"] / wmax) ** 0.6
        if s == t:
            x, y = pos[s]
            ax.add_patch(matplotlib.patches.Circle((x * 1.14, y * 1.14), 0.11, fill=False,
                                                   lw=lw * 0.6, color=color, alpha=0.6))
            continue
        ax.add_patch(FancyArrowPatch(pos[s], pos[t], connectionstyle="arc3,rad=0.18",
                                     arrowstyle="-|>,head_length=5,head_width=3",
                                     mutation_scale=1.2, lw=lw, color=color, alpha=0.55,
                                     shrinkA=16, shrinkB=18))
    freq = e.groupby("source")["count"].sum().reindex(nodes).fillna(1)
    for n in nodes:
        x, y = pos[n]
        size = 0.13 + 0.09 * (freq[n] / freq.max()) ** 0.5
        fc = INK if n in ("Start", "End") else color
        ax.add_patch(matplotlib.patches.Circle((x, y), size, color=fc, zorder=3, ec="white", lw=1.5))
        if n in ("Start", "End"):
            ax.text(x, y - size - 0.06, n, ha="center", va="top", fontsize=8.5, zorder=4)
        else:
            r = math.hypot(x, y) or 1.0
            ux, uy = x / r, y / r
            ax.text(x + ux * (size + 0.08), y + uy * (size + 0.08), n, fontsize=8.5, zorder=4,
                    ha="left" if ux > 0.3 else ("right" if ux < -0.3 else "center"),
                    va="bottom" if uy > 0.3 else ("top" if uy < -0.3 else "center"))
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-1.55, 1.5)
    ax.set_aspect("equal")


# Fixed positions so the two maps can be compared box by box (Figure 5.3).
_MAP_POS = {"Homepage": (0.0, 1.0), "Content": (1.25, 0.42), "Quiz": (1.25, -0.55),
            "Submit CMA": (0.3, -1.6), "Forum": (-1.25, 0.42), "Collaboration": (-1.25, -0.55),
            "Submit TMA": (-0.95, -1.6), "Submit Exam": (1.55, -1.6), "Other": (-2.25, -0.55)}
CYCLE = [("Content", "Quiz"), ("Quiz", "Submit CMA"), ("Submit CMA", "Homepage")]
GHOST = "#7D8C96"   # 3.5:1 on white: still visible, clearly secondary


def _box(ax, xy, text, fc, ec, ls="-", tc=INK, w=0.98, h=0.36):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2, ls=ls, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=9, color=tc, zorder=4)


def _edge(ax, p0, p1, color, lw, ls="-", alpha=1.0, rad=0.0, label=None, z=2, label_color=None):
    a = FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=6,head_width=3.5", mutation_scale=1.0,
                        lw=lw, color=color, alpha=alpha, ls=ls, shrinkA=22, shrinkB=24, zorder=z)
    ax.add_patch(a)
    if label:
        mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = (dx * dx + dy * dy) ** 0.5 or 1.0
        mx, my = mx - dy / L * 0.16, my + dx / L * 0.16
        ax.text(mx, my, label, ha="center", va="center", fontsize=8.5, color=label_color or color, zorder=5,
                fontweight="bold", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none"))


def draw_dfg_cycle(ax, edges: pd.DataFrame, color: str, title: str, min_share: float = 0.5):
    """Process map with fixed node positions and the assessment cycle highlighted.
    Common transitions (>= min_share of learners) are grey; cycle steps are always drawn,
    solid in the group colour when common and dashed grey when below the threshold."""
    ax.axis("off")
    e = edges[(edges["source"] != edges["target"])].copy()
    n = int(round((e["cases"] / e["case_share"]).replace([np.inf], np.nan).dropna().max())) \
        if {"cases", "case_share"} <= set(e.columns) and len(e) else None
    ax.set_title(title + (f"  (n = {n})" if n else ""), loc="left", fontsize=10.5)
    share = {(r.source, r.target): float(r.case_share) for r in e.itertuples()}
    common = e[e["case_share"] >= min_share]
    acts = set(common["source"]) | set(common["target"])
    acts |= {a for c in CYCLE for a in c if any(k[0] == a or k[1] == a for k in share)}
    acts -= {"Start", "End"}
    pos = dict(_MAP_POS)
    extra = [a for a in sorted(acts) if a not in pos]
    for i, a in enumerate(extra):
        pos[a] = (2.25, 0.42 - 1.0 * i)
    cyc = {(s, t) for s, t in CYCLE}
    wmax = max(common["count"].max() if len(common) else 1, 1)
    for r in common.itertuples():
        if (r.source, r.target) in cyc or r.source in ("Start",) or r.target in ("End",):
            continue
        if r.source not in pos or r.target not in pos:
            continue
        _edge(ax, pos[r.source], pos[r.target], "#B9C6C3", 0.6 + 2.2 * (r.count / wmax) ** 0.6,
              alpha=0.7, rad=0.12)
    for s, t in CYCLE:
        if s not in pos or t not in pos:
            continue
        v = share.get((s, t), 0.0)
        if v >= min_share:
            _edge(ax, pos[s], pos[t], color, 3.2, label=f"{v:.0%}", z=4)
        else:
            _edge(ax, pos[s], pos[t], GHOST, 1.2, ls=(0, (3, 3)), label=f"{v:.0%}", z=4,
                  label_color=MUTED)
    node_share = {}
    for (s, t), v in share.items():
        for a in (s, t):
            node_share[a] = max(node_share.get(a, 0.0), v)
    in_cycle = {a for c in CYCLE for a in c}
    for a in acts:
        if a not in pos:
            continue
        shown = node_share.get(a, 0.0) >= min_share
        if not shown:
            _box(ax, pos[a], a, "white", GHOST, ls=(0, (3, 3)), tc=MUTED)
        elif a in in_cycle and all(share.get(k, 0) >= min_share for k in CYCLE if a in k):
            _box(ax, pos[a], a, color, color, tc="white")
        else:
            _box(ax, pos[a], a, SURFACE_MUTED, RULE)
    stop = share.get(("Content", "End"), 0.0)
    ax.text(0.0, -2.2, f"Routes that stop on Content: {stop:.0%}", ha="center", va="center",
            fontsize=9, color=CONCERN if stop >= 0.25 else MUTED)
    ax.set_xlim(-2.0 if not extra else -2.6, 2.0 if not extra else 2.8)
    ax.set_ylim(-2.4, 1.35)
    ax.set_aspect("equal")


def fig_dfg_pair(e_s, e_u, min_share=0.5) -> Figure:
    fig = _fig(11, 5.4)
    a, b = fig.subplots(1, 2)
    draw_dfg_cycle(a, e_s, SUCCESS, "Successful learners (Pass/Distinction)", min_share)
    draw_dfg_cycle(b, e_u, CONCERN, "Unsuccessful learners (Fail/Withdrawn)", min_share)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=SUCCESS, lw=3.2, label="Assessment cycle (Content, Quiz, CMA)"),
               Line2D([], [], color="#B9C6C3", lw=2,
                      label=f"Other common transitions (at least {min_share:.0%} of learners)"),
               Line2D([], [], color=GHOST, lw=1.2, ls=(0, (3, 3)),
                      label=f"Below {min_share:.0%} of learners")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=8.5)
    return fig


def fig_dfg(edges, color, title, min_share=0.3) -> Figure:
    fig = _fig(7, 4.6)
    draw_dfg(fig.add_subplot(), edges, color, title, min_share)
    return fig


# --------------------------------------------------------------- Petri net
def draw_petri(ax, graph: dict, color: str, title: str):
    ax.set_title(title, loc="left")
    ax.axis("off")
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
    top = max(level.values(), default=0)
    for n in nodes:
        level.setdefault(n, top + 1)
    by: dict[int, list[str]] = {}
    for n, l in level.items():
        by.setdefault(l, []).append(n)
    pos = {n: (l, i - (len(ns) - 1) / 2) for l, ns in by.items() for i, n in enumerate(sorted(ns))}
    for e in graph["edges"]:
        ax.add_patch(FancyArrowPatch(pos[e["source"]], pos[e["target"]], arrowstyle="-|>",
                                     mutation_scale=8, lw=0.8, color=MUTED, shrinkA=7, shrinkB=7))
    for n, v in nodes.items():
        x, y = pos[n]
        if v["kind"] in ("place", "source", "sink"):
            fc = {"place": "white", "source": SUCCESS, "sink": INK}[v["kind"]]
            ax.plot(x, y, "o", ms=9, mfc=fc, mec=INK, mew=0.8, zorder=3)
        elif v["kind"] == "silent":
            ax.plot(x, y, "s", ms=5, color=INK, zorder=3)
        else:
            ax.plot(x, y, "s", ms=13, color=color, mec=INK, mew=0.6, zorder=3)
            ax.text(x, y + 0.28, v["label"], ha="center", fontsize=7.5, zorder=4)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.set_ylim(min(ys) - 0.8, max(ys) + 0.9)


def fig_petri(graph, color, title) -> Figure:
    fig = _fig(11, 3.8)
    draw_petri(fig.add_subplot(), graph, color, title)
    return fig


# ---------------------------------------------------------------- generic
def fig_hbar(labels, values, title, xlabel, colors=None, xlim=None, annotate=None,
             w=7.5, h=None) -> Figure:
    import textwrap
    labels = [textwrap.fill(str(l), 46) for l in labels]
    lines = sum(l.count("\n") + 1 for l in labels)
    h = h or max(2.6, 0.30 * lines + 0.12 * len(labels) + 1.0)
    fig = _fig(w, h)
    ax = fig.add_subplot()
    y = np.arange(len(labels))
    ax.barh(y, values, color=colors if colors is not None else SUCCESS, height=0.65)
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    if xlim:
        ax.set_xlim(*xlim)
    if annotate is not None:
        for yi, v, a in zip(y, values, annotate):
            ax.text(v, yi, f"  {a}", va="center", fontsize=8, color=MUTED)
    ax.axvline(0, color=RULE, lw=0.8)
    return fig


def fig_heatmap(mat, xlabels, ylabels, title, cmap_hi=SUCCESS, fmt="{:.2f}", w=7, h=None,
                log_color=False, xrot=20) -> Figure:
    from matplotlib.colors import LinearSegmentedColormap
    mat = np.asarray(mat, float)
    h = h or max(2.5, 0.42 * len(ylabels) + 1.2)
    fig = _fig(w, h)
    ax = fig.add_subplot()
    cmap = LinearSegmentedColormap.from_list("pl", ["#F5F7F6", cmap_hi])
    shown = np.log1p(np.clip(mat, 0, None)) if log_color else mat
    ax.imshow(shown, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=xrot, ha="right" if xrot else "center",
                  fontsize=8.5)
    ax.set_yticks(range(len(ylabels)), ylabels, fontsize=8.5)
    # text colour follows the same scale as the cell colour (imshow maps min..max to
    # light..dark), so white text only ever sits on dark cells
    fin = shown[np.isfinite(shown)]
    lo, hi = (float(fin.min()), float(fin.max())) if fin.size else (0.0, 1.0)
    span = (hi - lo) or 1.0
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            if np.isfinite(mat[i, j]):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if (shown[i, j] - lo) / span > 0.55 else INK)
    ax.set_title(title, loc="left")
    for sp in ax.spines.values():
        sp.set_visible(False)
    return fig


def fig_transition_pair(m_s, m_u, labels) -> Figure:
    """Observed week-to-week transitions for both outcome groups, side by side, with
    short panel titles so nothing is cut off."""
    from matplotlib.colors import LinearSegmentedColormap
    fig = _fig(10, 4.6)
    axes = fig.subplots(1, 2)
    for ax, m, title, col in ((axes[0], m_s, "Successful learners", SUCCESS),
                              (axes[1], m_u, "Unsuccessful learners", CONCERN)):
        m = np.asarray(m, float)
        cmap = LinearSegmentedColormap.from_list("t", ["#F5F7F6", col])
        ax.imshow(m, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
        ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
        ax.set_xlabel("To")
        ax.set_ylabel("From")
        ax.set_title(title, loc="left")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if m[i, j] > 0.55 else INK)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle("Observed week-to-week transitions (Viterbi paths)", x=0.03, ha="left",
                 fontsize=11, fontweight="bold", color=INK)
    return fig


# ------------------------------------------------------------------- RQ2
def fig_bic(sel: pd.DataFrame) -> Figure:
    fig = _fig(7, 3.6)
    ax = fig.add_subplot()
    ax.plot(sel["n_states"], sel["bic"], "-o", color=SUCCESS, label="BIC", lw=2)
    ax.plot(sel["n_states"], sel["aic"], ":o", color=MUTED, label="AIC", ms=4)
    ch = sel[sel["chosen"]]
    ax.plot(ch["n_states"], ch["bic"], "D", ms=11, color=CONCERN, label="Chosen")
    ax.set_xticks(sorted(int(k) for k in sel["n_states"]))   # K is a whole number
    ax.set_xlabel("Number of hidden states (K)")
    ax.set_ylabel("Information criterion")
    ax.set_title("Model selection over K", loc="left")
    ax.legend()
    return fig


def fig_state_area(dist: pd.DataFrame, k: int, names: list[str]) -> Figure:
    cols = state_colors(k)
    fig = _fig(11, 3.9)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, grp in zip(axes, ("Successful", "Unsuccessful")):
        d = dist[dist["group"] == grp].pivot_table(index="week", columns="state",
                                                    values="share", fill_value=0)
        d = d.reindex(columns=range(k), fill_value=0)
        if len(d):
            ax.stackplot(d.index, d.T.values, colors=cols, labels=names, alpha=0.95)
        ax.set_title(f"{grp} learners", loc="left")
        ax.set_xlabel("Week")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Share of learners")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    return fig


def fig_clusters(cs: pd.DataFrame) -> Figure:
    cs = cs.sort_values("unsuccessful_rate")
    cols = [_blend(v) for v in cs["unsuccessful_rate"]]
    return fig_hbar(cs["trajectory"].tolist(), cs["unsuccessful_rate"].to_numpy(),
                    "Fail/withdraw rate by engagement trajectory", "Fail/withdraw rate",
                    colors=cols, xlim=(0, 1.15),
                    annotate=[f"{n:,} learners" for n in cs["n_learners"]])


def _blend(v: float) -> str:
    a = np.array([int(SUCCESS[i:i + 2], 16) for i in (1, 3, 5)])
    b = np.array([int(CONCERN[i:i + 2], 16) for i in (1, 3, 5)])
    c = (a + (b - a) * float(np.clip(v, 0, 1))).astype(int)
    return "#" + "".join(f"{x:02x}" for x in c)


# ------------------------------------------------------------------- RQ1
def fig_activity_profile(p: pd.DataFrame) -> Figure:
    fig = _fig(9, 3.6)
    ax = fig.add_subplot()
    piv = p.pivot_table(index="activity", columns="group", values="events_per_learner", fill_value=0)
    x = np.arange(len(piv))
    for i, grp in enumerate(["Successful", "Unsuccessful"]):
        if grp in piv:
            ax.bar(x + (i - 0.5) * 0.38, piv[grp], width=0.38, color=GROUP_COLORS[grp], label=grp)
    ax.set_xticks(x, piv.index, rotation=15, ha="right")
    ax.set_ylabel("Events per learner")
    ax.set_title("How much each activity is used", loc="left")
    ax.legend()
    return fig


def fig_variants(v: pd.DataFrame) -> Figure:
    v = v.sort_values("n_learners")
    return fig_hbar(v["variant"].tolist(), v["n_learners"].to_numpy(),
                    "Most common early pathways (colour = fail/withdraw rate)", "Learners",
                    colors=[_blend(x) for x in v["unsuccessful_rate"]],
                    annotate=[f"{x:.0%}" for x in v["unsuccessful_rate"]], w=10)


# ------------------------------------------------------------------- RQ3
def fig_auc_by_week(mm: pd.DataFrame, weeks: list[int]) -> Figure:
    fig = _fig(8, 3.8)
    ax = fig.add_subplot()
    for fs, g in mm.groupby("feature_set"):
        g = g.sort_values("cutoff_week")
        mk = {"baseline": "o", "baseline+process": "s", "baseline+hmm": "^", "hybrid": "D"}.get(fs, "o")
        ax.errorbar(g["cutoff_week"], g["auc"], yerr=[g["auc"] - g["auc_lo"], g["auc_hi"] - g["auc"]],
                    fmt=mk, ms=6 if fs == "hybrid" else 5, capsize=3, color=FS_COLOR.get(fs, INK),
                    ls="-" if fs in ("hybrid", "baseline") else "--",
                    lw=2.6 if fs == "hybrid" else 1.4, label=FS_LABEL.get(fs, fs))
    ax.set_xticks(weeks)
    ax.set_xlabel("Cutoff week")
    ax.set_ylabel("AUC (2014 test presentations)")
    ax.set_title("Discrimination by cutoff week (95% bootstrap CI)", loc="left")
    ax.legend(fontsize=8)
    return fig


def fig_roc(r: pd.DataFrame, week: int) -> Figure:
    fig = _fig(5.2, 4.4)
    ax = fig.add_subplot()
    ax.plot([0, 1], [0, 1], ":", color=RULE)
    for fs, g in r.groupby("feature_set"):
        ax.plot(g["fpr"], g["tpr"], color=FS_COLOR.get(fs, INK), lw=2.4 if fs == "hybrid" else 1.3,
                label=FS_LABEL.get(fs, fs))
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(f"ROC curves at week {week}", loc="left")
    ax.legend(fontsize=8, loc="lower right")
    return fig


def fig_forest(c: pd.DataFrame) -> Figure:
    c = c.sort_values(["feature_set", "cutoff_week"]).reset_index(drop=True)
    fig = _fig(8, max(2.6, 0.38 * len(c) + 1.2))
    ax = fig.add_subplot()
    y = np.arange(len(c))
    ax.axvline(0, color=MUTED, ls=":")
    for i, r in c.iterrows():
        ax.errorbar(r["delta_auc"], i, xerr=[[r["delta_auc"] - r["delta_auc_lo"]],
                                             [r["delta_auc_hi"] - r["delta_auc"]]],
                    fmt="o", color=FS_COLOR.get(r["feature_set"], INK), capsize=3, ms=7)
    ax.set_yticks(y, [f"{FS_LABEL[f]}, week {w}" for f, w in zip(c["feature_set"], c["cutoff_week"])],
                  fontsize=8.5)
    ax.set_xlabel("Change in AUC versus clicks-only baseline")
    ax.set_title("Does the hybrid add value? (paired bootstrap 95% CI)", loc="left")
    return fig


def fig_importance(top: pd.DataFrame, linear: bool, title: str) -> Figure:
    cols = ([CONCERN if v > 0 else SUCCESS for v in top["importance"]] if linear else SUCCESS)
    return fig_hbar(top["name"].tolist(), top["importance"].to_numpy(), title,
                    "Standardised coefficient (+ raises concern)" if linear else "Impurity importance",
                    colors=cols)


# --------------------------------------------------------------- fairness
def fig_fairness(g: pd.DataFrame, title: str) -> Figure:
    fig = _fig(9, 3.8)
    ax = fig.add_subplot()
    x = np.arange(len(g))
    ax.bar(x - 0.2, g["recall"], 0.38, color=SUCCESS, label="Recall (struggling learners found)")
    ax.bar(x + 0.2, g["fpr"], 0.38, color=CONCERN, label="False positive rate")
    ax.scatter(x, g["base_rate"], marker="_", s=500, color=INK, lw=2.5, zorder=3,
               label="Actual fail/withdraw rate")
    ax.set_xticks(x, g["group"], rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Rate")
    ax.set_title(title, loc="left")
    ax.legend(fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.22))
    return fig


# ---------------------------------------------------------------- learner
def fig_weekly_activity(w: pd.DataFrame, peer: pd.Series) -> Figure:
    fig = _fig(9, 3.4)
    ax = fig.add_subplot()
    bottom = np.zeros(len(w))
    for c in [c for c in w.columns if c.startswith("clicks_")]:
        vals = w[c].to_numpy(float)
        if vals.sum() == 0:
            continue
        name = c.replace("clicks_", "")
        ax.bar(w["week"], vals, bottom=bottom, color=ACT_COLORS.get(name, MUTED), label=name, width=0.75)
        bottom += vals
    if len(peer):
        ax.plot(peer.index, peer.values, ":o", color=INK, lw=1.8, ms=4,
                label="Median of successful learners")
    ax.set_xlabel("Week")
    ax.set_ylabel("Clicks")
    ax.set_title("Weekly activity compared with successful learners on this module", loc="left")
    ax.legend(fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.18))
    return fig


def fig_state_probs(mine: pd.DataFrame, k: int, names: list[str]) -> Figure:
    fig = _fig(9, 2.9)
    ax = fig.add_subplot()
    cols = [f"p_state_{j}" for j in range(k)]
    if len(mine):
        ax.stackplot(mine["week"], mine[cols].T.values, colors=state_colors(k), labels=names)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Week")
    ax.set_ylabel("Probability")
    ax.set_title("Model confidence in each engagement pattern (forward algorithm)", loc="left")
    ax.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.0, 0.5))
    return fig


# ------------------------------------------------------------------- data
def fig_outcomes(coh: pd.DataFrame) -> Figure:
    tab = coh.groupby(["code_module", "final_result"]).size().unstack(fill_value=0)
    order = [c for c in ["Distinction", "Pass", "Fail", "Withdrawn"] if c in tab.columns]
    colors = {"Distinction": "#0B4F4A", "Pass": SUCCESS, "Fail": "#E0A35E", "Withdrawn": CONCERN}
    fig = _fig(9, 3.6)
    ax = fig.add_subplot()
    left = np.zeros(len(tab))
    for c in order:
        ax.barh(tab.index, tab[c], left=left, color=colors[c], label=c)
        left += tab[c].to_numpy()
    ax.set_xlabel("Learner enrolments")
    ax.set_title("Final results by module", loc="left")
    ax.legend(ncol=4, loc="upper left", bbox_to_anchor=(0, -0.15))
    return fig


def fig_state_donut(counts: list[int], names: list[str], title: str) -> Figure:
    """Share of learners in each engagement state: donut with the total in the middle and a
    text legend giving every count and share (never colour alone)."""
    fig = Figure(figsize=(9, 3.4), dpi=100)
    ax = fig.add_axes([0.02, 0.06, 0.36, 0.80])
    total = int(sum(counts))
    cols = state_colors(len(counts))
    if total == 0:
        ax.axis("off")
        ax.text(0.5, 0.5, "No learners registered at this week", ha="center", va="center", color=MUTED)
        return fig
    wedges, _ = ax.pie(counts, colors=cols, startangle=90, counterclock=False,
                       wedgeprops=dict(width=0.32, edgecolor="white", linewidth=2))
    # hover information for the app: each segment's angles and its full description
    fig._lp_hover = {"ax": ax, "r_in": 1 - 0.32, "r_out": 1.0,
                     "segments": [(w.theta1, w.theta2, f"{n}: {c} learners ({c / total:.0%})")
                                  for w, n, c in zip(wedges, names, counts) if c > 0]}
    ax.text(0, 0.08, f"{total}", ha="center", va="center", fontsize=22, fontweight="semibold", color=INK)
    ax.text(0, -0.22, "learners", ha="center", va="center", fontsize=9, color=MUTED)
    ax.set_aspect("equal")
    lg = fig.add_axes([0.44, 0.06, 0.54, 0.80])
    lg.axis("off")
    lg.set_xlim(0, 1)
    lg.set_ylim(0, len(counts))
    for i, (n, c, col) in enumerate(zip(names, counts, cols)):
        y = len(counts) - i - 0.5
        lg.scatter([0.02], [y], s=90, color=col)
        lg.text(0.07, y + 0.12, n, va="center", fontsize=10, fontweight="semibold", color=INK)
        lg.text(0.07, y - 0.22, f"{c} learners", va="center", fontsize=8.5, color=MUTED)
        lg.text(0.98, y, f"{c / total:.0%}", va="center", ha="right", fontsize=10, color=INK)
    fig.suptitle(title, x=0.03, ha="left", fontsize=11, fontweight="bold", color=INK)
    return fig


def hover_text(fig, x_disp: float, y_disp: float) -> str | None:
    """Text for the chart element under a point given in Matplotlib display coordinates
    (pixels at the figure's own dpi, origin bottom-left); None if there is nothing."""
    import math
    info = getattr(fig, "_lp_hover", None)
    if not info:
        return None
    ax = info["ax"]
    cx, cy = ax.transData.transform((0, 0))
    unit = ax.transData.transform((1, 0))[0] - cx
    if unit <= 0:
        return None
    dx, dy = x_disp - cx, y_disp - cy
    r = math.hypot(dx, dy) / unit
    if not (info["r_in"] <= r <= info["r_out"]):
        return None
    ang = math.degrees(math.atan2(dy, dx))
    for t1, t2, text in info["segments"]:
        lo, hi = min(t1, t2), max(t1, t2)
        for a in (ang, ang + 360, ang - 360):
            if lo <= a <= hi:
                return text
    return None


def fig_framework() -> Figure:
    """Conceptual framework (Figure 2.1) as a flow diagram. Short labels and wide boxes
    so the text fits when the window is narrow or Windows scaling is 125-150%."""
    fig = Figure(figsize=(11, 3.0), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 30)
    w, h = 14.5, 7.4
    boxes = {
        "logs": (1.0, 11.3, "VLE click\nlogs", INK),
        "ev": (19.5, 20.0, "Day-level\nevent log", SUCCESS),
        "wk": (19.5, 2.6, "Weekly\nsequences", SUCCESS),
        "pm": (38.0, 20.0, "Process mining\n(RQ1)", SUCCESS),
        "hmm": (38.0, 2.6, "Hidden Markov\nmodel (RQ2)", SUCCESS),
        "feat": (57.5, 11.3, "Early-detection\nfeatures", SUCCESS),
        "eval": (76.0, 11.3, "Validation and\nfairness (RQ3)", INK),
        "dash": (94.5, 11.3, "Tutor support\nview (RQ4)", CONCERN),
    }
    for key, (x, y, t, fc) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=fc, ec="none"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color="white", fontsize=9,
                fontweight="semibold", linespacing=1.25)
    links = [("logs", "ev"), ("logs", "wk"), ("ev", "pm"), ("wk", "hmm"), ("pm", "feat"),
             ("hmm", "feat"), ("feat", "eval"), ("eval", "dash")]
    for a, b in links:
        xa, ya = boxes[a][:2]
        xb, yb = boxes[b][:2]
        ax.add_patch(FancyArrowPatch((xa + w + 0.4, ya + h / 2), (xb - 0.4, yb + h / 2),
                                     arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.1))
    xa, ya = boxes["hmm"][:2]
    ax.add_patch(FancyArrowPatch((xa + w / 2, ya + h + 0.4), (xa + w / 2, boxes["pm"][1] - 0.4),
                                 arrowstyle="-|>", mutation_scale=10, color=MUTED, lw=1.1,
                                 ls=(0, (3, 2))))
    ax.text(xa + w / 2 + 1.0, 15.0, "states annotate\nprocess maps", fontsize=7.5, color=MUTED,
            va="center", ha="left")
    return fig


def fig_sus(res: pd.DataFrame, mean: float) -> Figure:
    fig = _fig(8, 2.8)
    ax = fig.add_subplot()
    ax.axvspan(0, 51.7, color="#FBF1E7")
    ax.axvspan(68, 100, color="#EAF2F0")
    roles = res["role"].astype(str)
    cats = sorted(roles.unique())
    ax.scatter(res["sus_score"], [cats.index(r) for r in roles], s=70, color=SUCCESS,
               edgecolor="white", zorder=3)
    ax.set_yticks(range(len(cats)), cats)
    ax.axvline(mean, color=INK, lw=2)
    ax.axvline(68, color=MUTED, ls=":")
    ax.set_ylim(-0.9, len(cats) - 0.1)
    ax.text(mean, len(cats) - 0.35, " mean", fontsize=8)
    ax.text(68, -0.75, " average (68)", fontsize=8, color=MUTED)
    ax.set_xlim(0, 100)
    ax.set_xlabel("SUS score")
    ax.set_title("System Usability Scale scores by role", loc="left")
    return fig
