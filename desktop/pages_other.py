"""Pages: Usability and usefulness evaluation (RQ4), Data and method, Ethics."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

from pathways.usability import (DASHBOARD_CRITERIA, NIELSEN_HEURISTICS, SEVERITY, SUS_ITEMS,
                                USEFULNESS_ITEMS, append_record, mean_ci, read_records,
                                sus_grade, sus_score)

from . import charts as C
from . import widgets as W
from .pages_core import Page
from .pages_research import clear, tabs


# =========================================================================
class EvaluationPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        b = self.b
        self.sus_path = self.s.evaluation_dir / "sus_responses.csv"
        self.heur_path = self.s.evaluation_dir / "heuristic_evaluation.csv"
        W.header(b, "Usability and usefulness evaluation",
                 "Collect System Usability Scale responses and perceived-usefulness ratings from tutors "
                 "or academic staff, or carry out the structured heuristic evaluation if recruitment is "
                 "not possible. Responses are stored on this computer.", tag="RQ4")
        self.t = tabs(b, ["Questionnaire", "Heuristic evaluation", "Results"])
        self._questionnaire(self.t[0])
        self._heuristic(self.t[1])
        self._results()

    def _likert(self, parent, text: str) -> tk.IntVar:
        var = tk.IntVar(value=0)
        row = ttk.Frame(parent)
        ttk.Label(row, text=text, wraplength=W.px(560), justify="left", width=80).pack(side="left", anchor="w")
        ttk.Label(row, text="Disagree", style="Muted.TLabel", font=W.SMALL).pack(side="left", padx=(8, 4))
        for v in range(1, 6):
            ttk.Radiobutton(row, text=str(v), value=v, variable=var).pack(side="left", padx=3)
        ttk.Label(row, text="Agree", style="Muted.TLabel", font=W.SMALL).pack(side="left", padx=4)
        row.pack(anchor="w", pady=3, fill="x")
        return var

    def _questionnaire(self, f):
        W.note(f, "Use only after ethics approval. Participants should first try the tutor workspace "
                  "(Learners to support and Learner profile). Do not enter names; use a participant code.")
        top = ttk.Frame(f)
        ttk.Label(top, text="Participant code").pack(side="left")
        self.code = ttk.Entry(top, width=12)
        self.code.pack(side="left", padx=(6, 20))
        ttk.Label(top, text="Role").pack(side="left")
        self.role = ttk.Combobox(top, state="readonly", width=22, values=[
            "Tutor", "Module lead", "Academic staff", "Learning technologist", "Other"])
        self.role.current(0)
        self.role.pack(side="left", padx=6)
        top.pack(anchor="w", pady=(0, 8))
        self.consent = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="I have read the participant information and consent to my anonymous "
                        "responses being used in this study. I know I can withdraw.",
                        variable=self.consent).pack(anchor="w", pady=(0, 10))
        ttk.Label(f, text="System Usability Scale (Brooke, 1996)", font=W.H3).pack(anchor="w", pady=(4, 4))
        self.sus = [self._likert(f, f"{i + 1}. {q}") for i, q in enumerate(SUS_ITEMS)]
        ttk.Label(f, text="Usefulness and interpretability", font=W.H3).pack(anchor="w", pady=(12, 4))
        self.use = {k: self._likert(f, q) for k, q in USEFULNESS_ITEMS}
        ttk.Label(f, text="What would make the tool more useful for supporting learners?").pack(anchor="w", pady=(10, 2))
        self.comment = tk.Text(f, height=4, font=W.BODY, wrap="word", relief="flat",
                               highlightthickness=1, highlightbackground=W.RULE)
        self.comment.pack(fill="x", pady=(0, 10))
        ttk.Button(f, text="Submit responses", style="Accent.TButton", command=self._submit).pack(anchor="w")

    def _submit(self):
        answers = [v.get() for v in self.sus]
        if not self.consent.get():
            messagebox.showerror("Learn-Pathway", "Consent is required before responses can be saved.")
            return
        if not self.code.get().strip():
            messagebox.showerror("Learn-Pathway", "Enter a participant code so responses can be withdrawn later.")
            return
        if 0 in answers:
            messagebox.showerror("Learn-Pathway", "Answer all ten SUS statements; the score is only valid when complete.")
            return
        score = sus_score(answers)
        rec = {"participant": self.code.get().strip(), "role": self.role.get(), "sus_score": score,
               **{f"sus_{i + 1}": v for i, v in enumerate(answers)},
               **{f"use_{k}": (v.get() or np.nan) for k, v in self.use.items()},
               "comment": self.comment.get("1.0", "end").strip()}
        append_record(self.sus_path, rec)
        g = sus_grade(score)
        messagebox.showinfo("Learn-Pathway", f"Saved. SUS score {score:.1f} (grade {g['grade']}, {g['adjective']}).")
        for v in self.sus + list(self.use.values()):
            v.set(0)
        self.code.delete(0, "end")
        self.comment.delete("1.0", "end")
        self.consent.set(False)
        self._results()

    def _heuristic(self, f):
        W.para(f, "Fallback evaluation (Proposal Section 3.7): rate each heuristic by the worst usability "
                  "problem found, using Nielsen's severity scale (0 = not a problem, 4 = catastrophic).")
        top = ttk.Frame(f)
        ttk.Label(top, text="Evaluator code").pack(side="left")
        self.evaluator = ttk.Entry(top, width=12)
        self.evaluator.pack(side="left", padx=6)
        top.pack(anchor="w", pady=(0, 8))
        self.h_rows = []
        grid = ttk.Frame(f)
        items = ([(h, n, "Nielsen and Molich (1990)") for h, n in NIELSEN_HEURISTICS] + DASHBOARD_CRITERIA)
        for i, (hid, name, src) in enumerate(items):
            ttk.Label(grid, text=f"{hid}  {name}", wraplength=W.px(420), justify="left").grid(row=i, column=0, sticky="w", pady=2)
            sev = ttk.Combobox(grid, state="readonly", width=18, values=list(SEVERITY.values()))
            sev.current(0)
            sev.grid(row=i, column=1, padx=8)
            note = ttk.Entry(grid, width=50)
            note.grid(row=i, column=2, sticky="w")
            self.h_rows.append((hid, name, src, sev, note))
        ttk.Label(grid, text="Severity", style="Muted.TLabel").grid(row=len(items), column=1)
        ttk.Label(grid, text="Problem found / evidence", style="Muted.TLabel").grid(row=len(items), column=2, sticky="w")
        grid.pack(anchor="w")
        ttk.Button(f, text="Save evaluation", style="Accent.TButton", command=self._save_heur).pack(anchor="w", pady=10)

    def _save_heur(self):
        ev = self.evaluator.get().strip()
        if not ev:
            messagebox.showerror("Learn-Pathway", "Enter an evaluator code.")
            return
        for hid, name, src, sev, note in self.h_rows:
            append_record(self.heur_path, {"evaluator": ev, "id": hid, "heuristic": name, "source": src,
                                           "severity": sev.current(), "note": note.get()})
        messagebox.showinfo("Learn-Pathway", "Heuristic evaluation saved.")
        self._results()

    def _results(self):
        f = self.t[2]
        clear(f)
        res = read_records(self.sus_path)
        if res.empty:
            W.para(f, "No questionnaire responses yet.")
        else:
            mean, lo, hi = mean_ci(res["sus_score"].to_numpy())
            g = sus_grade(mean)
            W.KpiRow(f, [("Responses", str(len(res)), ""),
                         ("Mean SUS", f"{mean:.1f}", "68 is the commonly cited average"),
                         ("95% CI", "n/a" if np.isnan(lo) else f"{lo:.1f} to {hi:.1f}", ""),
                         ("Grade", f"{g['grade']} ({g['adjective']})",
                          g["acceptability"] if g["acceptability"] == "Acceptable" else f"- {g['acceptability']}")])
            W.ChartPanel(f).show(C.fig_sus(res, mean))
            labels, vals = [], []
            for k, q in USEFULNESS_ITEMS:
                if f"use_{k}" in res.columns:
                    labels.append(q)
                    vals.append(res[f"use_{k}"].mean())
            if labels:
                W.ChartPanel(f).show(C.fig_hbar(labels, np.array(vals), "Perceived usefulness and "
                                                "interpretability", "Mean agreement (1-5)", xlim=(1, 5), w=9))
            ttk.Button(f, text="Export questionnaire data (CSV)",
                       command=lambda: self._export(res, "sus_responses")).pack(anchor="w", pady=(0, 10))
        he = read_records(self.heur_path)
        if not he.empty:
            ttk.Label(f, text="Heuristic evaluation summary", font=W.H3).pack(anchor="w", pady=(8, 4))
            summ = he.groupby(["id", "heuristic"]).agg(evaluators=("evaluator", "nunique"),
                                                       mean_severity=("severity", "mean"),
                                                       max_severity=("severity", "max")).reset_index()
            W.DataTable(f, [("id", "ID", 60, None), ("heuristic", "Heuristic", 420, None),
                            ("evaluators", "Evaluators", 90, None),
                            ("mean_severity", "Mean severity", 110, W.fmt_f2),
                            ("max_severity", "Worst severity", 110, None)], height=12,
                        export_name="heuristic_summary").load(summ)

    def _export(self, df, name):
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile=f"{name}.csv",
                                         filetypes=[("CSV file", "*.csv")])
        if p:
            df.to_csv(p, index=False)


# =========================================================================
EXPORT_SHEETS = ["metrics", "comparisons", "subgroups", "disparity", "conformance", "variants",
                 "activity_motifs", "hmm_selection", "cluster_summary", "state_motifs", "emissions",
                 "sensitivity", "validation", "intended"]


class DataPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        b, s = self.b, self.s
        m = s.manifest()
        W.header(b, "Data and method",
                 "How the data tables were validated and transformed, how sensitive the results are to "
                 "day-level timestamps, and how to export everything for your dissertation.")
        t = tabs(b, ["Validation", "Cohort", "Event log", "Ordering sensitivity", "Export and reproducibility"])

        v = s.table("validation")
        c = v["status"].value_counts()
        W.KpiRow(t[0], [("Checks passed", str(int(c.get("PASS", 0))), ""),
                        ("Warnings", str(int(c.get("WARN", 0))), ""),
                        ("Failures", str(int(c.get("FAIL", 0))), ""),
                        ("Information", str(int(c.get("INFO", 0))), "")])
        W.DataTable(t[0], [("table", "Table", 150, None), ("check", "Check", 200, None),
                           ("status", "Status", 80, None), ("detail", "Detail", 560, None)],
                    height=18, export_name="validation_report").load(v)

        coh = s.table("cohort")
        W.KpiRow(t[1], [("Training enrolments (2013)", f"{m['n_train']:,}", ""),
                        ("Test enrolments (2014)", f"{m['n_test']:,}", ""),
                        ("Modules", str(len(m["modules"])), ", ".join(m["modules"]))])
        W.ChartPanel(t[1]).show(C.fig_outcomes(coh))
        ex = s.table("exclusions")
        if len(ex):
            W.para(t[1], "Excluded: " + "; ".join(f"{r.reason} ({r.n_excluded})" for r in ex.itertuples()))
        W.para(t[1], "Learners who unregistered on or before the first day are excluded. For learners "
                     "who withdrew later, events and weeks after withdrawal are treated as the end of "
                     "the sequence rather than as inactivity, to avoid leaking the outcome.", muted=True)

        e = m["event_log"]
        W.KpiRow(t[2], [("Events", f"{e['n_events']:,}", ""), ("Cases", f"{e['n_cases']:,}", ""),
                        ("Activities", str(e["n_activities"]), ""),
                        ("Median events per learner", f"{e['events_per_case_median']:.0f}", "")])
        W.para(t[2], "Each event is one grouped activity on one day (case = learner on a module "
                     "presentation; activity = grouped VLE activity type or an assessment submission; "
                     f"within-day order follows the '{m['tie_breaking']}' rule).")
        W.DataTable(t[2], [("case_id", "Case", 180, None), ("activity", "Activity", 130, None),
                           ("timestamp", "Timestamp", 170, None), ("day", "Day", 60, None),
                           ("week", "Week", 60, None), ("clicks", "Clicks", 70, None)],
                    height=12).load(s.table("test_events").head(300))

        W.para(t[3], "The data gives daily click totals, so the order of different activities on the same day "
                     "is unknown. The event log is rebuilt with each tie-breaking rule and compared with "
                     "the canonical rule.")
        W.DataTable(t[3], [("rule", "Rule", 110, None), ("n_cases", "Learners sampled", 120, W.fmt_int),
                           ("n_edges", "Core edges", 90, None),
                           ("edge_jaccard_vs_canonical", "Edge overlap (Jaccard)", 160, W.fmt_f2),
                           ("edge_frequency_spearman", "Edge frequency rank corr.", 170, W.fmt_f2),
                           ("fitness_gap_successful_minus_unsuccessful", "Conformance gap", 130, W.fmt_f3),
                           ("variants_changed_vs_canonical", "Early variants changed", 160, W.fmt_pct)],
                    height=5, export_name="ordering_sensitivity").load(s.table("sensitivity"))
        W.note(t[3], "Read the conformance gap first: if successful learners conform more than "
                     "unsuccessful learners under every rule, the RQ1 conclusion does not depend on "
                     "the ordering assumption. The weekly HMM sequences do not depend on within-day "
                     "order at all.")

        f = t[4]
        W.para(f, "Export the key result tables to one Excel workbook (one sheet per table) for the "
                  "results chapter, or open the folder holding every stored result.")
        row = ttk.Frame(f)
        ttk.Button(row, text="Export results workbook (.xlsx)", style="Accent.TButton",
                   command=self.export_xlsx).pack(side="left")
        ttk.Button(row, text="Open results folder", command=lambda: app.open_folder(s.root)).pack(side="left", padx=8)
        row.pack(anchor="w", pady=(0, 10))
        ttk.Label(f, text="Run manifest", font=W.H3).pack(anchor="w", pady=(8, 4))
        txt = W.text_block(f, height=18)
        txt.insert("1.0", json.dumps(m, indent=2))

    def export_xlsx(self):
        p = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile="Learn-Pathway_results.xlsx",
                                         filetypes=[("Excel workbook", "*.xlsx")])
        if not p:
            return
        try:
            with pd.ExcelWriter(p) as xw:
                pd.json_normalize(self.s.manifest(), sep=".").T.reset_index().to_excel(
                    xw, sheet_name="manifest", index=False, header=["field", "value"])
                for name in EXPORT_SHEETS:
                    if self.s.has(name):
                        self.s.table(name).to_excel(xw, sheet_name=name[:31], index=False)
            messagebox.showinfo("Learn-Pathway", f"Saved {p}")
        except Exception as exc:
            messagebox.showerror("Learn-Pathway", f"Could not write the workbook:\n{exc}")


# =========================================================================
class AboutPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        b = self.b
        W.header(b, "Ethics, responsible use and limitations",
                 "The system makes judgements about people, so its design keeps tutors in the decision "
                 "loop, avoids labelling learners, and reports where it may work less well.")
        W.section(b, "How the tool is designed to be used")
        for i, t in enumerate([
            "A highlighted learner is a prompt for supportive contact, never an automated decision, "
            "grade or sanction (Tzimas and Demetriadis, 2021).",
            "The tutor sees why a learner was highlighted, in plain language faithful to the model, "
            "and decides whether to act (Khosravi et al., 2022).",
            "Suggestions are support levels and actions, not risk labels; learner codes are pseudonyms "
            "and demographic data is not shown in the tutor workspace.",
            "Performance is audited across gender, age band, deprivation and disability (Baker and "
            "Hawn, 2022), and results are reported even when unfavourable."], 1):
            W.para(b, f"{i}.  {t}")
        W.section(b, "Data protection")
        W.para(b, "The data is public, anonymised secondary data (CC-BY). No attempt is made to re-identify "
                  "individuals, and the raw data is not redistributed. All processing happens on this "
                  "computer; nothing is uploaded. Evaluation responses are stored locally under participant "
                  "codes, with informed consent and the right to withdraw. Data analysis begins only after "
                  "university ethics approval.")
        W.section(b, "Limitations")
        for t in [
            "Coarse timestamps: the data records daily totals, so the order of activities within a day is "
            "assumed; its effect is tested in the ordering sensitivity analysis.",
            "State labels summarise click patterns; naming them does not establish a learner's "
            "motivation or cognitive state.",
            "The number of states is chosen with BIC and an interpretability rule; estimation can reach "
            "local optima, mitigated by several random starts.",
            "Temporal validation (2013 to 2014) is stricter than random splits, but results come from one "
            "institution and one dataset; transfer to campus-based courses is untested.",
            "Equal error rates across groups do not guarantee equal benefit from interventions.",
            "Generic nudges often show minimal effects at scale (Kizilcec et al., 2020); the tool aims to "
            "inform tailored tutor contact rather than automate it."]:
            W.para(b, "\u2022  " + t)
        W.section(b, "About")
        W.para(b, "Learn-Pathway 1.0. MSc Artificial Intelligence and Computer Science dissertation "
                  "software (LDSCI7237), Adefolake Mariam Olanrewaju. Supervisor: Dr Fatemeh Parsa.",
               muted=True)
