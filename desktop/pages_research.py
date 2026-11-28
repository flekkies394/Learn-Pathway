"""Pages: Learning pathways (RQ1), Engagement states (RQ2), Early detection
(RQ3) and the Fairness audit."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np
import pandas as pd

from pathways.evaluation import MODEL_LABELS
from pathways.features import pretty_name

from . import charts as C
from . import widgets as W
from .pages_core import Page


def tabs(parent, names: list[str]) -> list[ttk.Frame]:
    nb = ttk.Notebook(parent)
    frames = []
    for n in names:
        f = ttk.Frame(nb, padding=(4, 12, 4, 4))
        nb.add(f, text=n)
        frames.append(f)
    nb.pack(fill="both", expand=True)
    return frames


def clear(frame):
    for w in frame.winfo_children():
        w.destroy()


# =========================================================================
class PathwaysPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        b, s = self.b, self.s
        self.dfg = s.table("dfg")
        hmm = s.hmm()
        self.short = hmm["short_labels"]
        W.header(b, "Learning pathways of successful and unsuccessful learners",
                 "Process discovery on the day-level event log shows how learners move between "
                 "course activities. Comparing learners who passed with those who failed or "
                 "withdrew shows where their pathways diverge.", tag="RQ1")
        bar = ttk.Frame(b)
        self.mod = W.labeled_combo(bar, "Module", sorted(self.dfg["module"].unique()))
        self.mod.bind("<<ComboboxSelected>>", lambda e: self.render())
        bar.pack(anchor="w", pady=(0, 10))
        self.t = tabs(b, ["Process maps", "Discovered models", "Variants", "Conformance",
                          "Differences", "Recurring motifs", "Maps by engagement state"])
        # process-map controls live outside render so the slider keeps its value
        ctl = ttk.Frame(self.t[0])
        ttk.Label(ctl, text="Show transitions used by at least this share of learners:").pack(side="left")
        self.thr = tk.DoubleVar(value=0.5)
        self.thr_lab = ttk.Label(ctl, text="50%", width=5)
        ttk.Scale(ctl, from_=0.0, to=1.0, variable=self.thr, length=260,
                  command=lambda v: self.thr_lab.configure(text=f"{float(v):.0%}")).pack(side="left", padx=8)
        self.thr_lab.pack(side="left")
        ttk.Button(ctl, text="Redraw", command=self._maps).pack(side="left", padx=8)
        ctl.pack(anchor="w", pady=(0, 8))
        self.map_panel = W.ChartPanel(self.t[0])
        W.para(self.t[0], f"Within-day ordering rule: {s.manifest()['tie_breaking']} (see Data and "
                          "method for the sensitivity analysis). Boxes sit in the same place on both maps. "
                          "The assessment cycle (Content, Quiz, CMA submission) is drawn in colour with "
                          "the share of learners who make each step; dashed lines and boxes fall below "
                          "the chosen share.",
               muted=True)
        sctl = ttk.Frame(self.t[6])
        self.state = W.labeled_combo(sctl, "Engagement state",
                                     [f"S{j + 1} {x}" for j, x in enumerate(self.short)], width=30)
        self.state.bind("<<ComboboxSelected>>", lambda e: self._state_map())
        sctl.pack(anchor="w", pady=(0, 8))
        self.state_panel = ttk.Frame(self.t[6])
        self.state_panel.pack(fill="both", expand=True)
        self.render()

    def render(self):
        self._maps()
        mod = self.mod.get()
        s = self.s
        # models
        f = self.t[1]; clear(f)
        models = s.process_models()
        if not models:
            W.note(f, "Inductive Miner models need PM4Py. It was not available during this run, so "
                      "the DFG-based analyses on the other tabs were used instead.", "caution")
        else:
            W.para(f, "Inductive Miner (infrequent variant) on a seeded sample of learners per "
                      "group, converted to Petri nets. Squares are activities, small black squares "
                      "are silent steps, circles are places.")
            for grp in ("Successful", "Unsuccessful"):
                mm = models.get(f"{mod}|{grp}")
                if mm:
                    W.ChartPanel(f).show(C.fig_petri(mm["graph"], C.GROUP_COLORS[grp],
                                                     f"{grp} learners ({mm['n_cases']} sampled)"))
                    t = W.text_block(f, height=3)
                    t.insert("1.0", "Process tree: " + mm["tree"])
        # variants
        f = self.t[2]; clear(f)
        v = s.table("variants")
        v = v[v["module"] == mod]
        W.para(f, "The most common early pathways: the first steps of each learner's activity "
                  "sequence with consecutive repeats merged. Colour and the percentage show the "
                  "share who went on to fail or withdraw.")
        W.ChartPanel(f).show(C.fig_variants(v))
        # conformance
        f = self.t[3]; clear(f)
        conf = s.table("conformance")
        c = conf[conf["module"] == mod]
        W.para(f, "How well does each group's behaviour fit the model of each group? A model of "
                  "successful learners that fits unsuccessful learners poorly indicates genuinely "
                  "different pathways.")
        measures = [("stochastic_conformance", "Stochastic conformance (1 = identical transition mix)"),
                    ("dfg_fitness", "Structural fitness against the core successful pathway"),
                    ("token_fitness", "Token-replay fitness (PM4Py)"),
                    ("token_precision", "Token-replay precision (PM4Py)")]
        for col, name in measures:
            if col in c.columns and c[col].notna().any():
                piv = c.pivot(index="model_group", columns="log_group", values=col)
                W.ChartPanel(f, toolbar=False).show(C.fig_heatmap(
                    piv.values, [f"{x} learners'\nbehaviour" for x in piv.columns],
                    [f"Model of {y} learners" for y in piv.index], name, fmt="{:.3f}", w=7, h=2.6,
                    xrot=0))
        it = s.table("intended")
        it = it[it["module"] == mod]
        ttk.Label(f, text="Conformance with the intended course structure", font=W.H3).pack(anchor="w", pady=(6, 4))
        if len(it) and bool(it["usable"].iloc[0]):
            r = it.iloc[0]
            W.para(f, f"Reconstructed from planned weeks of {r['planned_site_coverage']:.0%} of VLE sites "
                      f"and assessment dates ({r['presentation']}):")
            W.para(f, r["intended_trace"], muted=True)
            W.KpiRow(f, [("Successful learners: steps consistent with design", f"{r['fitness_successful']:.0%}", ""),
                         ("Unsuccessful learners: steps consistent with design", f"{r['fitness_unsuccessful']:.0%}", "")])
            W.note(f, "Repeating an activity counts as consistent with the design. Learners who do "
                      "less can look more 'conformant' because they make fewer unplanned moves, so "
                      "read this together with activity volumes.", "caution")
        else:
            W.para(f, "Too few VLE sites have planned weeks in this module to reconstruct the intended "
                      "structure; conformance uses the successful learners' pathway instead.")
        # differences
        f = self.t[4]; clear(f)
        prof = s.table("activity_profile")
        W.ChartPanel(f).show(C.fig_activity_profile(prof[prof["module"] == mod]))
        d = self.dfg[self.dfg["module"] == mod].pivot_table(index=["source", "target"], columns="group",
                                                             values="case_share", fill_value=0)
        if {"Successful", "Unsuccessful"} <= set(d.columns):
            d["diff"] = d["Successful"] - d["Unsuccessful"]
            d = d.reset_index()
            d["name"] = d["source"] + " to " + d["target"]
            top = pd.concat([d.nlargest(8, "diff"), d.nsmallest(5, "diff")]).drop_duplicates("name")
            top = top.sort_values("diff")
            W.ChartPanel(f).show(C.fig_hbar(
                top["name"].tolist(), top["diff"].to_numpy(),
                "Transitions that most distinguish the groups (green: more common when successful)",
                "Share of successful minus share of unsuccessful learners",
                colors=[C.SUCCESS if x > 0 else C.CONCERN for x in top["diff"]]))
        # motifs
        f = self.t[5]; clear(f)
        W.para(f, "Three-step activity motifs ranked by lift: the fail/withdraw rate among learners "
                  "showing the motif divided by the rate expected from their modules. Lift above 1 "
                  "marks a candidate ineffective pathway.")
        W.DataTable(f, [("motif", "Motif", 360, None), ("n_learners", "Learners", 90, W.fmt_int),
                        ("unsuccessful_rate", "Fail/withdraw rate", 130, W.fmt_pct),
                        ("expected_rate", "Expected rate", 110, W.fmt_pct),
                        ("lift", "Lift", 80, W.fmt_f2)], height=16,
                    export_name="activity_motifs").load(s.table("activity_motifs").head(60))
        self._state_map()

    def _maps(self):
        mod = self.mod.get()
        d = self.dfg[self.dfg["module"] == mod]
        self.map_panel.show(C.fig_dfg_pair(d[d["group"] == "Successful"], d[d["group"] == "Unsuccessful"],
                                           float(self.thr.get())))

    def _state_map(self):
        clear(self.state_panel)
        mod, j = self.mod.get(), self.state.current()
        sd = self.s.table("state_dfg")
        e = sd[(sd["code_module"] == mod) & (sd["state"] == j)]
        W.para(self.state_panel, "The event log annotated with each week's decoded HMM state: what "
                                 "learners actually do while in each engagement pattern.")
        W.ChartPanel(self.state_panel).show(C.fig_dfg(e, C.state_colors(len(self.short))[j],
                                                      f"Pathway while in S{j + 1} {self.short[j]}", 0.3))
        mix = self.s.table("state_mix")
        mx = mix[(mix["code_module"] == mod) & (mix["state"] == j)].sort_values("share")
        if len(mx):
            W.ChartPanel(self.state_panel).show(C.fig_hbar(
                mx["activity"].tolist(), mx["share"].to_numpy(), "Activity mix in this state",
                "Share of events", colors=[C.ACT_COLORS.get(a, C.MUTED) for a in mx["activity"]]))


# =========================================================================
class StatesPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        b, s = self.b, self.s
        hmm = s.hmm()
        k, short = hmm["n_states"], hmm["short_labels"]
        names = [f"S{j + 1} {x}" for j, x in enumerate(short)]
        W.header(b, "Latent engagement states and how learners move between them",
                 "A Gaussian hidden Markov model summarises each learner's weekly activity as a "
                 "sequence of a few engagement patterns. The patterns are inferred from clicks, not "
                 "observed directly, so their names describe activity, not motivation.", tag="RQ2")
        W.legend(b, short)
        t = tabs(b, ["State profiles", "Model selection", "Transitions", "Over time", "Trajectories and motifs"])

        # Plain-language summary first: name, then the key numbers, then the detail
        W.section(t[0], "What a typical week looks like in each state")
        cols = C.state_colors(len(short))
        for info in hmm["states"]:
            j = int(info["state"])
            row = tk.Frame(t[0], bg=W.PANEL, highlightbackground=W.CARD_RULE, highlightthickness=1)
            tk.Frame(row, bg=cols[j], width=W.px(6)).pack(side="left", fill="y")
            body = tk.Frame(row, bg=W.PANEL)
            body.pack(side="left", fill="x", expand=True, padx=W.px(14), pady=W.px(10))
            top = tk.Frame(body, bg=W.PANEL)
            top.pack(anchor="w", fill="x")
            tk.Label(top, text=f"S{j + 1}  {info['label']}", font=W.H3, bg=W.PANEL,
                     fg=W.INK).pack(side="left")
            if j in hmm["low_states"]:
                tk.Label(top, text="  Low engagement  ", font=(W.SANS_SEMI, 8), bg="#FEF3E6",
                         fg=W.CONCERN).pack(side="left", padx=(W.px(10), 0))
            clicks, days = info.get("typical_weekly_clicks"), info.get("typical_active_days")
            if clicks is not None and days is not None:
                tk.Label(body, text=f"About {clicks:.0f} clicks a week  \u00b7  active on about {days:.1f} days",
                         font=W.BODY_B, bg=W.PANEL, fg=W.INK).pack(anchor="w", pady=(W.px(4), 0))
            desc = str(info.get("description", ""))
            if "mostly " in desc:
                mix = desc.split("mostly ", 1)[1].rstrip(".")
                tk.Label(body, text=f"Mostly {mix}", font=W.BODY, bg=W.PANEL,
                         fg=W.MUTED).pack(anchor="w")
            elif clicks is None or days is None:
                tk.Label(body, text=desc, font=W.BODY, bg=W.PANEL, fg=W.MUTED).pack(anchor="w")
            row.pack(fill="x", pady=(0, W.px(8)))
        W.note(t[0], "Labels are generated from the emission profiles and describe observed activity. "
                     "Calling a state 'disengaged' would impose a psychological meaning the data "
                     "cannot fully support (Fan et al., 2022).", "caution")

        W.section(t[0], "The numbers behind the states")
        em = s.table("emissions").pivot(index="state", columns="feature", values="natural_value")
        W.ChartPanel(t[0]).show(C.fig_heatmap(
            em.values, ["Active days\nper week" if c == "active_days" else f"{c} clicks\nper week"
                        for c in em.columns],
            names, "Typical week in each state (emission means)", fmt="{:.1f}", log_color=True, w=9,
            xrot=0))

        sel = s.table("hmm_selection")
        W.ChartPanel(t[1]).show(C.fig_bic(sel))
        W.para(t[1], f"Selection rule: {hmm['selection_rule']}. Each K was fitted from several random "
                     f"starts and the best solution kept (backend: {hmm['backend']}; "
                     f"{hmm['n_train_sequences']:,} training sequences from the 2013 presentations).")
        W.DataTable(t[1], [("n_states", "K", 50, None), ("loglik", "Log-likelihood", 140, W.fmt_f2),
                           ("n_params", "Parameters", 90, None), ("bic", "BIC", 120, W.fmt_f2),
                           ("aic", "AIC", 120, W.fmt_f2), ("converged", "Converged", 90, None),
                           ("chosen", "Chosen", 80, None), ("lowest_bic", "Lowest BIC", 90, None)],
                    height=8).load(sel)

        A = np.array(hmm["params"]["transmat"])
        W.ChartPanel(t[2]).show(C.fig_heatmap(A, names, names, "Estimated week-to-week transition "
                                              "probabilities (rows: from, columns: to)", cmap_hi=C.INK, w=9))
        tr = s.table("transitions")
        mats = {}
        for grp in ("Successful", "Unsuccessful"):
            m = tr[tr["group"] == grp].pivot(index="state", columns="to", values="prob")
            mats[grp] = m.reindex(index=range(k), columns=range(k)).fillna(0).values
        W.ChartPanel(t[2]).show(C.fig_transition_pair(
            mats["Successful"], mats["Unsuccessful"], [f"S{j + 1}" for j in range(k)]))

        self.dist = s.table("state_distribution")
        bar = ttk.Frame(t[3])
        mods = ["All modules"] + sorted(m for m in self.dist["code_module"].unique() if m != "All modules")
        cb = W.labeled_combo(bar, "Module", mods)
        bar.pack(anchor="w", pady=(0, 8))
        panel = W.ChartPanel(t[3])

        def draw(_=None):
            panel.show(C.fig_state_area(self.dist[self.dist["code_module"] == cb.get()], k, names))
        cb.bind("<<ComboboxSelected>>", draw)
        draw()
        W.para(t[3], "Withdrawn learners leave the sequence after withdrawal (end-of-sequence, not "
                     "inactivity), so later weeks show learners still registered.", muted=True)

        W.para(t[4], "Learners clustered by the share of time spent in each state in the early, "
                     "middle and late thirds of their sequence.")
        W.ChartPanel(t[4]).show(C.fig_clusters(s.table("cluster_summary")))
        ttk.Label(t[4], text="State motifs associated with poor outcomes", font=W.H3).pack(anchor="w", pady=(6, 4))
        W.para(t[4], "Three consecutive state changes ranked by lift over the module-adjusted expected "
                     "fail/withdraw rate: the clearest candidates for ineffective pathways expressed as "
                     "engagement dynamics.")
        W.DataTable(t[4], [("motif_named", "Motif", 300, None), ("motif", "States", 120, None),
                           ("n_learners", "Learners", 90, W.fmt_int),
                           ("unsuccessful_rate", "Fail/withdraw rate", 130, W.fmt_pct),
                           ("expected_rate", "Expected", 90, W.fmt_pct), ("lift", "Lift", 70, W.fmt_f2)],
                    height=12, export_name="state_motifs").load(s.table("state_motifs").head(40))


# =========================================================================
class DetectionPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        b, s = self.b, self.s
        self.m = s.manifest()
        self.met, self.comp = s.table("metrics"), s.table("comparisons")
        W.header(b, "Early detection: how early, and does the hybrid add value?",
                 "Models trained on the 2013 presentations predict fail or withdraw for the 2014 "
                 "presentations using only data recorded up to each cutoff week. The clicks-only "
                 "baseline is compared with process-mining features, HMM features and both together.",
                 tag="RQ3")
        bar = ttk.Frame(b)
        # Open on the headline result (random forest, week 8); every model and week stays selectable
        self.model = tk.StringVar(value="random_forest" if "random_forest" in MODEL_LABELS
                                  else "logistic_regression")
        W.radio_row(bar, "Model", [(v, k) for k, v in MODEL_LABELS.items()], self.model, self.render)
        self.week = tk.IntVar(value=8 if 8 in self.m["cutoff_weeks"] else self.m["cutoff_weeks"][0])
        W.radio_row(bar, "Cutoff week", [(f"Week {w}", w) for w in self.m["cutoff_weeks"]], self.week, self.render)
        bar.pack(anchor="w", pady=(0, 10))
        self.area = ttk.Frame(b)
        self.area.pack(fill="both", expand=True)
        self.render()

    def render(self):
        clear(self.area)
        a, model, week = self.area, self.model.get(), self.week.get()
        mm = self.met[self.met["model"] == model]
        cur = mm[mm["cutoff_week"] == week].set_index("feature_set")
        if {"hybrid", "baseline"} <= set(cur.index):
            h, bl = cur.loc["hybrid"], cur.loc["baseline"]
            W.KpiRow(a, [("Hybrid AUC", f"{h['auc']:.3f}", f"{h['auc'] - bl['auc']:+.3f} vs baseline"),
                         ("Recall (fail/withdraw found)", f"{h['recall']:.0%}", ""),
                         ("Precision", f"{h['precision']:.0%}", ""),
                         ("Learners flagged", f"{h['flag_rate']:.0%}", "")])
        t = tabs(a, ["AUC by week", "All metrics", "Hybrid vs baseline", "ROC curves", "What drives the score"])
        W.ChartPanel(t[0]).show(C.fig_auc_by_week(mm, self.m["cutoff_weeks"]))
        W.para(t[0], f"Decision threshold chosen on training-year out-of-fold predictions to reach "
                     f"{self.m.get('target_recall', 0.75):.0%} recall for the unsuccessful class, then "
                     "applied unchanged to the test year.", muted=True)

        show = mm.copy()
        show["features"] = show["feature_set"].map(C.FS_LABEL)
        for col in ("auc", "precision", "recall", "f1"):
            show[f"{col}_ci"] = [f"{v:.3f} ({lo:.3f} to {hi:.3f})" for v, lo, hi in
                                 zip(show[col], show[f"{col}_lo"], show[f"{col}_hi"])]
        W.DataTable(t[1], [("cutoff_week", "Week", 60, None), ("features", "Features", 170, None),
                           ("auc_ci", "AUC (95% CI)", 200, None), ("pr_auc", "PR-AUC", 80, W.fmt_f3),
                           ("precision_ci", "Precision (95% CI)", 200, None),
                           ("recall_ci", "Recall (95% CI)", 200, None), ("f1_ci", "F1 (95% CI)", 200, None),
                           ("flag_rate", "Flagged", 80, W.fmt_pct), ("n_test", "Test learners", 100, W.fmt_int)],
                    height=12, export_name="early_detection_metrics").load(show)

        c = self.comp[self.comp["model"] == model].copy()
        W.ChartPanel(t[2]).show(C.fig_forest(c))
        c["features"] = c["feature_set"].map(C.FS_LABEL)
        c["verdict"] = np.where(c["delta_auc_lo"] > 0, "Better",
                                np.where(c["delta_auc_hi"] < 0, "Worse", "No clear difference"))
        W.DataTable(t[2], [("cutoff_week", "Week", 60, None), ("features", "Features", 170, None),
                           ("delta_auc", "Change in AUC", 110, W.fmt_f3),
                           ("delta_auc_lo", "CI low", 90, W.fmt_f3), ("delta_auc_hi", "CI high", 90, W.fmt_f3),
                           ("p_boot_auc", "Bootstrap p (no gain)", 150, W.fmt_f3),
                           ("delta_recall", "Change in recall", 120, W.fmt_f3),
                           ("verdict", "Verdict", 160, None)], height=8,
                    export_name="hybrid_vs_baseline").load(c)
        W.note(t[2], "A confidence interval that includes zero means the data do not show a clear "
                     "difference. A null result still answers RQ3; the interpretability value of the "
                     "hybrid features is assessed separately in the evaluation.")

        roc = self.s.table("roc")
        W.ChartPanel(t[3]).show(C.fig_roc(roc[(roc["model"] == model) & (roc["cutoff_week"] == week)], week))

        imp = self.s.table("importance")
        i = imp[(imp["model"] == model) & (imp["cutoff_week"] == week) & (imp["feature_set"] == "hybrid")].copy()
        i = i[~i["feature"].str.startswith("module_")]
        i["name"] = i["feature"].map(pretty_name)
        i["size"] = i["importance"].abs()
        W.ChartPanel(t[4]).show(C.fig_importance(i.nlargest(15, "size").sort_values("size"),
                                                 model == "logistic_regression",
                                                 f"Top features of the hybrid model, week {week}"))


# =========================================================================
class FairnessPage(Page):
    ATTR = {"gender": "Gender", "age_band": "Age band", "imd_band": "Deprivation (IMD band)",
            "disability": "Declared disability"}

    def __init__(self, parent, app):
        super().__init__(parent, app)
        b, s = self.b, self.s
        self.m = s.manifest()
        self.sub, self.disp = s.table("subgroups"), s.table("disparity")
        W.header(b, "Fairness audit across learner groups",
                 "Slicing analysis of the test-year predictions by the demographic groups available in "
                 "the data. Fairness is measured, not assumed: a model can be accurate overall and still "
                 "miss more struggling learners in one group than another.")
        bar = ttk.Frame(b)
        self.model = W.labeled_combo(bar, "Model", list(MODEL_LABELS.values()), width=20)
        self.fs = W.labeled_combo(bar, "Features", list(C.FS_LABEL.values()), width=22,
                                  default=C.FS_LABEL["hybrid"])
        self.week = W.labeled_combo(bar, "Cutoff week", [str(w) for w in self.m["cutoff_weeks"]], width=8)
        self.attr = W.labeled_combo(bar, "Group by", list(self.ATTR.values()), width=24)
        for cb in (self.model, self.fs, self.week, self.attr):
            cb.bind("<<ComboboxSelected>>", lambda e: self.render())
        bar.pack(anchor="w", pady=(0, 10))
        self.area = ttk.Frame(b)
        self.area.pack(fill="both", expand=True)
        self.render()

    def render(self):
        clear(self.area)
        a = self.area
        model = {v: k for k, v in MODEL_LABELS.items()}[self.model.get()]
        fs = {v: k for k, v in C.FS_LABEL.items()}[self.fs.get()]
        week = int(self.week.get())
        attr = {v: k for k, v in self.ATTR.items()}[self.attr.get()]
        d = self.disp[(self.disp["model"] == model) & (self.disp["feature_set"] == fs)
                      & (self.disp["cutoff_week"] == week)]
        if len(d):
            W.KpiRow(a, [(f"Recall ratio: {self.ATTR.get(r['attribute'], r['attribute'])}",
                          f"{r['recall_ratio']:.2f}",
                          r["status"] if r["status"] == "Within tolerance" else "- Review")
                         for _, r in d.iterrows()])
        g = self.sub[(self.sub["model"] == model) & (self.sub["feature_set"] == fs)
                     & (self.sub["cutoff_week"] == week) & (self.sub["attribute"] == attr)].sort_values("group")
        W.ChartPanel(a).show(C.fig_fairness(g, f"{self.ATTR[attr]}: detection performance by group"))
        W.DataTable(a, [("group", "Group", 140, None), ("n", "Learners", 90, W.fmt_int),
                        ("base_rate", "Fail/withdraw rate", 130, W.fmt_f2), ("auc", "AUC", 80, W.fmt_f3),
                        ("recall", "Recall", 80, W.fmt_f3), ("fpr", "False positive rate", 130, W.fmt_f3),
                        ("precision", "Precision", 90, W.fmt_f3), ("flag_rate", "Flagged", 80, W.fmt_pct),
                        ("reliable", "Enough learners", 120, None)], height=10,
                    export_name="fairness_subgroups").load(g)
        W.note(a, f"Recall ratio = lowest group recall / highest group recall; below "
                  f"{self.m.get('fairness_tolerance', 0.8)} is flagged for review. Groups smaller than "
                  "the configured minimum are shown but excluded from the ratios. Equal recall does not "
                  "guarantee equal benefit, and mitigation algorithms do not reliably improve fairness "
                  "(Deho et al., 2022), so outputs remain prompts for tutor judgement.", "caution")
