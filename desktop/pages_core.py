"""Pages: Import and run, Overview, Learners to support, Learner profile."""
from __future__ import annotations

import queue
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from pathways.usability import append_record, read_records

from . import charts as C
from . import widgets as W
from .importer import check_source
from .runner import AnalysisRunner, build_config


def pseudonym(case_id: str) -> str:
    import hashlib
    return "L-" + hashlib.sha1(str(case_id).encode()).hexdigest()[:6].upper()


class Page(W.ScrollFrame):
    def __init__(self, parent, app):
        super().__init__(parent)
        self.app = app
        self.s = app.store
        self.b = self.body


# =========================================================================
class ImportPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        self.running = False
        self.runner = None
        self.data_dir: Path | None = None
        self.t0 = 0.0
        b = self.b
        W.header(b, "Import data and run the analysis",
                 "Choose the learning data: the seven CSV tables, or the .zip file that contains "
                 "them. Learn-Pathway checks the files, then runs the full analysis: process "
                 "mining, hidden Markov models, early detection and the fairness audit. "
                 "Everything stays on this computer.")

        W.section(b, "1. Choose the data")
        row = ttk.Frame(b)
        ttk.Button(row, text="Choose Data", style="Accent.TButton", command=self.pick_data).pack(side="left")
        row.pack(anchor="w", pady=(0, 4))
        W.para(b, "Select the downloaded .zip file, or open the data folder and select any one of "
                  "its CSV files.", muted=True)
        self.src_label = ttk.Label(b, text="No data chosen yet.", style="Muted.TLabel")
        self.src_label.pack(anchor="w", pady=(0, 6))
        self.table = W.DataTable(b, [("table", "File", 190, None), ("status", "Status", 120, None),
                                     ("size", "Size (MB)", 100, W.fmt_f2), ("detail", "Detail", 420, None)],
                                 height=7)
        self.demo = tk.BooleanVar(value=False)
        ttk.Checkbutton(b, text="No data yet: use demonstration data (made-up learners; results are "
                        "not research findings)", variable=self.demo,
                        command=self._update_buttons).pack(anchor="w", pady=(4, 0))

        W.section(b, "2. Options")
        opt = ttk.Frame(b)
        self.quick = tk.BooleanVar(value=False)
        ttk.Checkbutton(opt, text="Quick run (fewer random starts and bootstrap samples)",
                        variable=self.quick).grid(row=0, column=0, columnspan=4, sticky="w")
        self.formal = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt, text="Include formal process models (PM4Py Petri nets; adds a few minutes, "
                        "each step is time-limited)", variable=self.formal).grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(opt, text="Modules to analyse (comma separated, blank = all):").grid(
            row=2, column=0, sticky="w", pady=(8, 0))
        self.modules = ttk.Entry(opt, width=28)
        self.modules.grid(row=2, column=1, sticky="w", padx=8, pady=(8, 0))
        ttk.Label(opt, text="Hidden states to test, from").grid(row=3, column=0, sticky="w", pady=(8, 0))
        self.kmin = tk.Spinbox(opt, from_=2, to=8, width=4, font=W.BODY)
        self.kmax = tk.Spinbox(opt, from_=2, to=10, width=4, font=W.BODY)
        self.kmin.delete(0, "end"); self.kmin.insert(0, "2")
        self.kmax.delete(0, "end"); self.kmax.insert(0, "5")
        self.kmin.grid(row=3, column=1, sticky="w", padx=8, pady=(8, 0))
        ttk.Label(opt, text="to").grid(row=3, column=2, sticky="w", pady=(8, 0))
        self.kmax.grid(row=3, column=3, sticky="w", padx=8, pady=(8, 0))
        opt.pack(anchor="w")

        W.section(b, "3. Run")
        runrow = ttk.Frame(b)
        self.run_btn = ttk.Button(runrow, text="Run analysis", style="Accent.TButton",
                                  command=self.start, state="disabled")
        self.run_btn.pack(side="left")
        self.cancel_btn = ttk.Button(runrow, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=8)
        self.time_label = ttk.Label(runrow, text="", font=W.BODY_B)
        self.time_label.pack(side="left", padx=10)
        runrow.pack(anchor="w", pady=(0, 6))
        self.step_label = ttk.Label(b, text="", style="Muted.TLabel")
        self.step_label.pack(anchor="w", pady=(0, 4))
        self.bar = ttk.Progressbar(b, mode="determinate", maximum=100)
        self.bar.pack(fill="x", pady=(0, 8))
        self.log = W.text_block(b, height=14)

        self._loaded_note = None
        if self.s.ready():
            m = self.s.manifest()
            self._loaded_note = W.note(
                b, f"Results from {m['created_at'].replace('T', ' ')} ({m['data_source']}) are "
                   "loaded. Running again replaces them.")
        ttk.Button(b, text="Open the Learn-Pathway data folder",
                   command=lambda: app.open_folder()).pack(anchor="w")

    # -- data selection
    def pick_data(self):
        f = filedialog.askopenfilename(
            title="Choose Data: the .zip file, or any CSV file in the data folder",
            filetypes=[("Data files (.zip or .csv)", "*.zip *.csv"), ("All files", "*.*")])
        if f:
            path = Path(f)
            self._check(path if path.suffix.lower() == ".zip" else path.parent)

    def _check(self, path: Path):
        self.src_label.configure(text=f"Checking {path} ...")
        self.update_idletasks()
        try:
            checks, folder = check_source(path)
        except Exception as exc:
            messagebox.showerror("Learn-Pathway", f"Could not read {path}:\n{exc}")
            return
        self.table.load(pd.DataFrame([{"table": f"{c.table}.csv", "status": c.status,
                                       "size": c.size_mb, "detail": c.detail} for c in checks]))
        self.data_dir = folder
        if folder:
            self.demo.set(False)
            self.src_label.configure(text=f"All seven data files found in {folder}")
        else:
            bad = [c.table for c in checks if c.status != "OK"]
            self.src_label.configure(text=f"Not ready: check {', '.join(bad)} (see table).")
        self._update_buttons()

    def _update_buttons(self):
        ok = (self.data_dir is not None or self.demo.get()) and not self.running
        self.run_btn.configure(state="normal" if ok else "disabled")
        self.cancel_btn.configure(state="normal" if self.running else "disabled")

    # -- running
    def start(self):
        try:
            kmin, kmax = int(self.kmin.get()), int(self.kmax.get())
            assert 2 <= kmin <= kmax <= 10
        except Exception:
            messagebox.showerror("Learn-Pathway", "Hidden states: choose numbers with 2 <= from <= to <= 10.")
            return
        mods = [m.strip().upper() for m in self.modules.get().split(",") if m.strip()]
        cfg = build_config(self.data_dir, self.demo.get(), self.quick.get(), mods, (kmin, kmax),
                           self.formal.get())
        self.log.delete("1.0", "end")
        self.bar["value"] = 0
        self._clear_done()
        self.step_label.configure(text="Starting...")
        self.runner = AnalysisRunner(cfg, self.demo.get())
        self.runner.start()
        self.running = True
        self.t0 = time.time()
        self._update_buttons()
        self.after(300, self._poll)

    def cancel(self):
        if self.runner and self.running:
            if messagebox.askyesno("Learn-Pathway", "Stop the analysis? Results from the previous "
                                                     "complete run, if any, stay available."):
                self.runner.cancel()
                self._finish("Analysis cancelled.")

    def _show_done(self, el: int) -> None:
        """Success panel under the progress bar, instead of jumping to another page.
        The user decides when to move on (user control and freedom)."""
        self._clear_done()
        box = tk.Frame(self.step_label.master, bg="#E6F4F1")
        tk.Frame(box, bg=W.SUCCESS, width=W.px(4)).pack(side="left", fill="y")
        inner = tk.Frame(box, bg="#E6F4F1")
        inner.pack(side="left", fill="x", expand=True, padx=14, pady=10)
        tk.Label(inner, text=f"Analysis complete in {el // 60:d} min {el % 60:02d} s",
                 font=W.H3, bg="#E6F4F1", fg=W.INK, anchor="w").pack(fill="x")
        try:
            stamp = self.app.store.manifest()["created_at"].replace("T", " ")
        except Exception:
            stamp = "now"
        tk.Label(inner, text=f"New results saved ({stamp}). Every results page now shows them; "
                             "the log above stays here until you leave this page.", font=W.BODY,
                 bg="#E6F4F1",
                 fg=W.INK, anchor="w", justify="left").pack(fill="x", pady=(2, 8))
        ttk.Button(inner, text="Open the overview  \u2192", style="Accent.TButton",
                   command=lambda: self.app.show("overview")).pack(anchor="w")
        try:
            box.pack(fill="x", pady=(4, 10), after=self.log)
        except Exception:
            box.pack(fill="x", pady=(4, 10))
        self._done_box = box
        try:  # the old "results from ..." note now describes replaced results
            if self._loaded_note is not None:
                self._loaded_note.destroy()
                self._loaded_note = None
        except Exception:
            pass

    def _clear_done(self) -> None:
        box = getattr(self, "_done_box", None)
        if box is not None:
            try:
                box.destroy()
            except Exception:
                pass
            self._done_box = None

    def _finish(self, text):
        self.running = False
        self.step_label.configure(text=text)
        self._update_buttons()

    def _poll(self):
        if not self.running:
            return
        el = int(time.time() - self.t0)
        self.time_label.configure(text=f"Elapsed {el // 60:d}:{el % 60:02d}")
        try:
            while True:
                kind, payload = self.runner.q.get_nowait()
                if kind == "log":
                    self.log.insert("end", payload + "\n")
                    self.log.see("end")
                elif kind == "progress":
                    frac, step = payload
                    self.bar["value"] = 100 * frac
                    self.step_label.configure(text=f"{100 * frac:.0f}%  {step}")
                elif kind == "done":
                    self.bar["value"] = 100
                    self._finish(f"Finished in {el // 60:d} min {el % 60:02d} s.")
                    self.app.results_changed()
                    self._show_done(el)   # stay on this page: the log remains readable
                    return
                elif kind == "error":
                    self.log.insert("end", "\n" + payload)
                    self.log.see("end")
                    self._finish("The analysis stopped.")
                    last = payload.strip().splitlines()[-1]
                    messagebox.showerror("Learn-Pathway", f"The analysis stopped:\n\n{last}\n\n"
                                         "The full details are in the log box.")
                    return
        except queue.Empty:
            pass
        if not self.runner.alive():
            code = self.runner.exitcode()
            self._finish("The analysis stopped unexpectedly.")
            messagebox.showerror("Learn-Pathway", f"The analysis stopped unexpectedly (code {code}). "
                                 "This usually means the computer ran out of memory. Close other "
                                 "programs, or type a few modules (for example AAA, BBB) under "
                                 "'Modules to analyse', then run again.")
            return
        self.after(300, self._poll)


# =========================================================================
def _other_reason(reasons: str) -> str:
    """First reason that adds something the other columns don't already show
    (missed assessments and days since activity have their own columns)."""
    parts = [p for p in str(reasons).split(" || ") if p]
    for p in parts:
        if "not submitted" not in p and "No recorded study activity" not in p:
            return p
    return parts[0] if parts else ""


class OverviewPage(Page):
    def __init__(self, parent, app):
        super().__init__(parent, app)
        b, s = self.b, self.s
        m, hmm = s.manifest(), s.hmm()
        W.header(b, "Seeing how a learner's pathway goes wrong, early enough to help",
                 "Process mining shows the order in which learners move through course "
                 "activities; a hidden Markov model estimates the engagement pattern behind "
                 "those clicks. Together they flag learners whose pathway resembles those that "
                 "ended in failure or withdrawal, and explain why, so tutors can offer timely support.")
        if m["data_source"].startswith("Demonstration"):
            W.note(b, "You are viewing made-up demonstration data in the required format. Every "
                      "screen works exactly as it will with the real dataset, but the numbers are "
                      "not research findings. Use 'Import data and run' and Choose Data to analyse real data.",
                   "caution")
        weeks = sorted(int(w) for w in m["cutoff_weeks"])
        wk = 8 if 8 in weeks else weeks[len(weeks) // 2]
        try:
            self._tutor_block(b, s, hmm, wk)
        except Exception:
            pass
        W.section(b, "Research results")
        met = s.table("metrics")
        mdl = "random_forest" if (met["model"] == "random_forest").any() else m["dashboard_model"]
        r = met[(met["model"] == mdl) & (met["cutoff_week"] == wk)].set_index("feature_set")
        auc_txt, delta = "n/a", ""
        if {"hybrid", "baseline"} <= set(r.index):
            auc_txt = f"{r.loc['hybrid', 'auc']:.2f}"
            delta = (f"{r.loc['hybrid', 'auc'] - r.loc['baseline', 'auc']:+.2f} vs clicks only "
                     f"({mdl.replace('_', ' ')})")
        rule = {"bic": "chosen by lowest BIC", "bic_elbow": "chosen by the BIC elbow",
                "fixed": "fixed number"}.get(hmm["selection_rule"], hmm["selection_rule"])
        W.KpiRow(b, [("Learner enrolments analysed", f"{m['n_cases']:,}", "one learner on one module"),
                     ("Failed or withdrew", f"{m['unsuccessful_rate']:.0%}", "of enrolments"),
                     ("Engagement states found", str(hmm["n_states"]), rule),
                     (f"Early-warning AUC, week {wk}", auc_txt, delta)])
        W.section(b, "How the evidence fits together")
        W.para(b, "The conceptual framework from Chapter 2 (Figure 2.1), implemented as the "
                  "analysis behind this application.", muted=True)
        W.ChartPanel(b, toolbar=False).show(C.fig_framework())
        W.section(b, "Where to go next")
        row = ttk.Frame(b)
        for text, key in [("Learners to support", "support"), ("Learning pathways (RQ1)", "pathways"),
                          ("Engagement states (RQ2)", "states"), ("Early detection (RQ3)", "detection"),
                          ("Evaluation (RQ4)", "evaluation")]:
            ttk.Button(row, text=text, command=lambda k=key: app.show(k)).pack(side="left", padx=(0, 8))
        row.pack(anchor="w", pady=(0, 10))
        W.section(b, "Research questions")
        for q in [
            "RQ1  What learning pathways can be discovered from VLE interaction logs, and how do "
            "they differ between learners who pass and those who fail or withdraw?",
            "RQ2  To what extent can HMMs reveal latent engagement states and transitions that "
            "characterise ineffective pathways?",
            "RQ3  How early in a course can ineffective pathways be detected with acceptable "
            "accuracy, and does combining process-based and HMM-based features improve on an "
            "aggregate-feature baseline?",
            "RQ4  How can these findings be communicated through a dashboard that tutors find "
            "useful, understandable and appropriate for supporting learners?"]:
            W.para(b, q)


    def _tutor_block(self, b, s, hmm, wk: int) -> None:
        """Tutor-first summary: support levels, engagement states and the learners who most
        need contact, all at one week of the latest (test) presentations."""
        sl = s.table("support_list")
        v = sl[sl["cutoff_week"] == wk].copy()
        if v.empty:
            return
        n = len(v)
        counts = v["support_level"].value_counts()
        act = ttk.Frame(b)
        ttk.Button(act, text="Review priority learners  \u2192", style="Accent.TButton",
                   command=lambda: self.app.show("support")).pack(side="left")
        act.pack(anchor="w", pady=(0, 6))
        W.section(b, f"Support at a glance, week {wk}")
        W.para(b, f"Learners on the latest presentations who were still registered at week {wk}, "
                  "as a tutor would have seen them then.", muted=True)
        W.KpiRow(b, [(lv, str(int(counts.get(lv, 0))), f"of {n} learners")
                     for lv in ("Priority contact", "Check in", "No action indicated")])
        short = hmm["short_labels"]
        if "current_state_rank" in v.columns:
            st = v["current_state_rank"].dropna().astype(int).value_counts()
            W.ChartPanel(b, toolbar=False).show(C.fig_state_donut(
                [int(st.get(j, 0)) for j in range(len(short))],
                [f"S{j + 1} {x}" for j, x in enumerate(short)],
                f"Engagement states at week {wk}"))
            W.note(b, "States describe observed activity, not learner motivation.", "caution")
        W.section(b, "Learners needing attention")
        pri = v[v["support_level"] == "Priority contact"]
        top = pri.sort_values("prob", ascending=False).head(5)
        W.para(b, f"The {len(top)} highest-risk of the {len(pri)} learners flagged for priority contact "
                  f"at week {wk} (both latest presentations). The full list, by presentation, is in "
                  "Learners to support. Learner codes are pseudonyms; double-click a learner to open "
                  "their profile.", muted=True)
        top = top.assign(
            learner=top["case_id"].map(pseudonym),
            pattern=top["current_state_rank"].map(
                lambda x: f"S{int(x) + 1} {short[int(x)]}" if pd.notna(x) else ""),
            missed=[f"{int(a)} of {int(d)}" if pd.notna(d) else f"{int(a)}"
                    for a, d in zip(top["missed_assessments"],
                                    top["assessments_due"] if "assessments_due" in top else [None] * len(top))],
            main_reason=top["reasons"].fillna("").map(_other_reason) if "reasons" in top else "")
        tbl = W.DataTable(b, [("learner", "Learner", 100, None), ("pattern", "Current pattern", 170, None),
                              ("days_since_last_activity", "Days since active", 130, W.fmt_int, "center"),
                              ("missed", "Assessments missed", 150, None, "center"),
                              ("main_reason", "Other evidence", 420, None)], height=min(5, max(1, len(top))))
        tbl.load(top)

        def _open(t=tbl):
            r = t.selected()
            if r is not None:
                self.app.session.update(profile_case=r["case_id"], profile_week=int(wk))
                self.app.show("profile")
        tbl.on_double(_open)
        row = ttk.Frame(b)
        ttk.Button(row, text="Open learner profile", command=_open).pack(side="left")
        ttk.Button(row, text="Open Learners to support  \u2192",
                   command=lambda: self.app.show("support")).pack(side="left", padx=8)
        row.pack(anchor="w", pady=(0, 6))


# =========================================================================
class SupportPage(Page):
    # Short, comparable columns first so they stay on screen with the learner code; the long
    # text follows (and appears in full in the details panel under the table).
    COLS = [("learner", "Learner", 90, None), ("support_level", "Suggested support", 130, None),
            ("pattern", "Current pattern", 150, None),
            ("days_since_last_activity", "Days since active", 120, W.fmt_int, "center"),
            ("missed_txt", "Missed assessments", 150, None, "center"),
            ("clicks_total", "Clicks so far", 100, W.fmt_int, "center"),
            ("main_reason", "Main reason", 420, None),
            ("first_action", "Suggested first step", 300, None),
            ("final_result", "Final result", 110, None)]

    def __init__(self, parent, app):
        super().__init__(parent, app)
        b, s = self.b, self.s
        self.short = s.hmm()["short_labels"]
        self.sl = s.table("support_list")
        m = s.manifest()
        W.header(b, "Learners to support",
                 "Learners whose study pattern so far resembles pathways that often ended in failure "
                 "or withdrawal, with the evidence behind each suggestion. Use it as a prompt for "
                 "supportive contact, alongside what you already know about the learner.")
        W.note(b, "Simulated live view: the latest presentations (test cohort) are shown as they "
                  "looked at the chosen week, using only data recorded up to that week.")
        f = ttk.Frame(b)
        mods = sorted(self.sl["code_module"].unique())
        self.mod = W.labeled_combo(f, "Module", mods)
        self.pres = W.labeled_combo(f, "Presentation", [])
        self.week = tk.IntVar(value=8 if 8 in m["cutoff_weeks"] else m["cutoff_weeks"][0])
        W.radio_row(f, "Course week", [(f"Week {w}", w) for w in m["cutoff_weeks"]], self.week, self.refresh)
        f.pack(anchor="w", pady=(0, 10))
        g = ttk.Frame(b)
        self.lv = {lv: tk.BooleanVar(value=lv != "No action indicated")
                   for lv in ("Priority contact", "Check in", "No action indicated")}
        ttk.Label(g, text="Show:", style="Muted.TLabel").pack(side="left")
        for lv, var in self.lv.items():
            ttk.Checkbutton(g, text=lv, variable=var, command=self.refresh).pack(side="left", padx=6)
        ttk.Label(g, text="   Find learner code:", style="Muted.TLabel").pack(side="left")
        self.search = ttk.Entry(g, width=12)
        self.search.pack(side="left", padx=4)
        self.search.bind("<KeyRelease>", lambda e: self.refresh())
        self.reveal = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="Evaluation mode: show final results", variable=self.reveal,
                        command=self.refresh).pack(side="left", padx=16)
        g.pack(anchor="w", pady=(0, 10))
        self.kpi_holder = ttk.Frame(b)
        self.kpi_holder.pack(fill="x")
        self.count = ttk.Label(b, text="", font=W.H3)
        self.count.pack(anchor="w", pady=(4, 4))
        self.table = W.DataTable(b, self.COLS, height=16)
        self.table.on_double(self.open_profile)
        # Details of the selected learner, in full: long reasons are never cut off here
        self.detail = tk.Frame(b, bg=W.PANEL, highlightbackground=W.CARD_RULE, highlightthickness=1)
        self.detail_title = tk.Label(self.detail, text="Select a learner to see the full reasons "
                                     "and suggested first step.", font=W.H3, bg=W.PANEL, fg=W.INK,
                                     anchor="w", justify="left")
        self.detail_title.pack(fill="x", padx=16, pady=(12, 4))
        self.detail_body = tk.Label(self.detail, text="", font=W.BODY, bg=W.PANEL, fg=W.INK,
                                    anchor="w", justify="left", wraplength=W.px(900))
        self.detail_body.pack(fill="x", padx=16, pady=(0, 12))
        W.autowrap(self.detail_body, self.detail, margin=40, cap=1100)
        self.detail.pack(fill="x", pady=(0, 12))
        self.table.tree.bind("<<TreeviewSelect>>", lambda e: self._show_detail())
        btns = ttk.Frame(b)
        ttk.Button(btns, text="Open learner profile", style="Accent.TButton",
                   command=self.open_profile).pack(side="left")
        ttk.Button(btns, text="Export this list (CSV)", command=self.export).pack(side="left", padx=8)
        btns.pack(anchor="w", pady=(0, 12))
        W.para(b, "Double-click a learner to open their profile. 'Check in' uses the threshold that, "
                  "on earlier presentations, found about three in four learners who later failed or "
                  "withdrew; 'Priority contact' is stricter with fewer false alarms. Learner codes are "
                  "pseudonyms and demographic data is never shown here.", muted=True)
        self.mod.bind("<<ComboboxSelected>>", lambda e: self._pres_options())
        self.pres.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        self._pres_options()

    def _pres_options(self):
        p = sorted(self.sl.loc[self.sl["code_module"] == self.mod.get(), "code_presentation"].unique())
        self.pres.configure(values=p)
        if p:
            self.pres.set(p[0])
        self.refresh()

    def refresh(self):
        v = self.sl[(self.sl["code_module"] == self.mod.get())
                    & (self.sl["code_presentation"] == self.pres.get())
                    & (self.sl["cutoff_week"] == self.week.get())].copy()
        counts = v["support_level"].value_counts()
        for w in self.kpi_holder.winfo_children():
            w.destroy()
        W.KpiRow(self.kpi_holder, [("Learners still registered", f"{len(v):,}", ""),
                                   ("Priority contact", str(int(counts.get("Priority contact", 0))), ""),
                                   ("Check in", str(int(counts.get("Check in", 0))), ""),
                                   ("No action indicated", str(int(counts.get("No action indicated", 0))), "")])
        v["learner"] = v["case_id"].map(pseudonym)
        v["pattern"] = v["current_state_rank"].map(
            lambda x: f"S{int(x) + 1} {self.short[int(x)]}" if pd.notna(x) else "")
        due = v["assessments_due"] if "assessments_due" in v else pd.Series([None] * len(v), index=v.index)
        v["missed_txt"] = [f"{int(a)} of {int(d)}" if pd.notna(d) else f"{int(a)}"
                           for a, d in zip(v["missed_assessments"].fillna(0), due)]
        v["main_reason"] = v["reasons"].fillna("").str.split(r" \|\| ").str[0]
        v["first_action"] = v["actions"].fillna("").str.split(r" \|\| ").str[0]
        v = v[v["support_level"].isin([k for k, var in self.lv.items() if var.get()])]
        q = self.search.get().strip().upper()
        if q:
            v = v[v["learner"].str.contains(q, regex=False)]
        order = {"Priority contact": 0, "Check in": 1, "No action indicated": 2}
        v = v.assign(_o=v["support_level"].map(order)).sort_values(["_o", "prob"], ascending=[True, False])
        if not self.reveal.get():
            v = v.assign(final_result="(hidden)")
        self.view = v
        if len(v):
            self.count.configure(text=f"{len(v):,} learners shown", foreground=W.INK)
        else:
            self.count.configure(text="No learners match these filters. Tick more support levels "
                                      "above, or clear the learner code search.",
                                 foreground=W.MUTED)
        self.table.load(v)
        tree = self.table.tree
        for lvl, tint in (("Priority contact", "#FDECE2"), ("Check in", "#FEF6E7")):
            tree.tag_configure(lvl, background=tint)
        for iid, lvl in zip(tree.get_children(), v["support_level"]):
            if lvl in ("Priority contact", "Check in"):
                tree.item(iid, tags=(lvl,))

    def _show_detail(self):
        r = self.table.selected()
        if r is None:
            return
        reasons = [x for x in str(r.get("reasons", "") or "").split(" || ") if x]
        actions = [x for x in str(r.get("actions", "") or "").split(" || ") if x]
        self.detail_title.configure(text=f"{r.get('learner', '')}  \u00b7  {r.get('support_level', '')}")
        lines = []
        if reasons:
            lines.append("Why: " + reasons[0])
            lines += ["      " + x for x in reasons[1:]]
        if actions:
            lines.append("Suggested first step: " + actions[0])
        lines.append("Double-click the row, or use Open learner profile, for the full picture.")
        self.detail_body.configure(text="\n".join(lines))

    def open_profile(self):
        r = self.table.selected()
        if r is None:
            messagebox.showinfo("Learn-Pathway", "Select a learner in the table first.")
            return
        self.app.session.update(profile_case=r["case_id"], profile_week=int(self.week.get()))
        self.app.show("profile")

    def export(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv",
                                            initialfile=f"support_{self.mod.get()}_{self.pres.get()}_w{self.week.get()}.csv",
                                            filetypes=[("CSV file", "*.csv")])
        if path:
            self.view[["learner", "support_level", "pattern", "reasons", "actions"]].to_csv(path, index=False)


# =========================================================================
class ProfilePage(Page):
    @staticmethod
    def _missed_text(r, week) -> tuple[str, str]:
        """'2 of 3' with the period, so the number always has its reference."""
        missed = int(r["missed_assessments"])
        due = r.get("assessments_due") if hasattr(r, "get") else None
        if due is None or pd.isna(due):
            return f"{missed}", "run the analysis again to show how many were due"
        due = int(due)
        if due == 0:
            return "0 of 0", f"none due before week {week}"
        return f"{missed} of {due}", f"assessments due before week {week} (exam excluded)"

    def __init__(self, parent, app):
        super().__init__(parent, app)
        b, s = self.b, self.s
        hmm = s.hmm()
        self.k, self.short = hmm["n_states"], hmm["short_labels"]
        self.names = [f"S{j + 1} {x}" for j, x in enumerate(self.short)]
        self.sl = s.table("support_list")
        m = s.manifest()
        W.header(b, "Learner profile",
                 "One learner's study pathway up to the selected week: what they did, the engagement "
                 "pattern it suggests, and why they were highlighted.")
        f = ttk.Frame(b)
        weeks = m["cutoff_weeks"]
        self.week = tk.IntVar(value=app.session.get("profile_week", weeks[0]))
        W.radio_row(f, "Course week", [(f"Week {w}", w) for w in weeks], self.week, self._learners)
        self.learner = W.labeled_combo(f, "Learner (highest concern first)", [], width=58)
        self.learner.bind("<<ComboboxSelected>>", lambda e: self.render())
        f.pack(anchor="w", pady=(0, 10))
        self.area = ttk.Frame(b)
        self.area.pack(fill="both", expand=True)
        self._learners(initial=app.session.get("profile_case"))

    def _learners(self, initial=None):
        pool = self.sl[self.sl["cutoff_week"] == self.week.get()].sort_values("prob", ascending=False)
        self.ids = pool["case_id"].tolist()
        labels = [f"{pseudonym(c)}  ({mo} {pr}, {lv})" for c, mo, pr, lv in
                  zip(pool["case_id"], pool["code_module"], pool["code_presentation"], pool["support_level"])]
        self.learner.configure(values=labels)
        cur = initial or self.app.session.get("profile_case")
        idx = self.ids.index(cur) if cur in self.ids else 0
        if labels:
            self.learner.current(idx)
        self.render()

    def render(self):
        for w in self.area.winfo_children():
            w.destroy()
        if not self.ids:
            W.para(self.area, "No learners at this week.")
            return
        case = self.ids[self.learner.current()]
        self.app.session["profile_case"] = case
        week = self.week.get()
        r = self.sl[(self.sl["case_id"] == case) & (self.sl["cutoff_week"] == week)].iloc[0]
        a = self.area
        top = ttk.Frame(a)
        ttk.Label(top, text=pseudonym(case), font=H2_FONT).pack(side="left")
        W.badge(top, r["support_level"]).pack(side="left", padx=12)
        top.pack(anchor="w")
        W.para(a, f"Module {r['code_module']}, presentation {r['code_presentation']}, as at the start "
                  f"of week {week}.", muted=True)

        ttk.Label(a, text="Weekly engagement pattern", font=W.H3).pack(anchor="w", pady=(8, 2))
        W.legend(a, self.short)
        online = self.s.online_states(week)
        mine = online[online["case_id"] == case].sort_values("week")
        W.PathwayStrip(a, self.short).draw(mine["online_state"].tolist())
        W.para(a, "Each tile is a week, coloured by the most likely pattern given the data up to that "
                  "week (forward algorithm). Point at a tile for its name.", muted=True)

        cols = ttk.Frame(a)
        left, right = ttk.Frame(cols), ttk.Frame(cols)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 20))
        right.grid(row=0, column=1, sticky="nsew")
        cols.columnconfigure(0, weight=1, uniform="c")
        cols.columnconfigure(1, weight=1, uniform="c")
        ttk.Label(left, text="Why this learner was highlighted", font=W.H3).pack(anchor="w", pady=(4, 4))
        for x in [x for x in str(r["reasons"]).split(" || ") if x and x != "nan"]:
            W.para(left, "\u2022  " + x, width=440)
        ttk.Label(right, text="Suggested supportive actions", font=W.H3).pack(anchor="w", pady=(4, 4))
        for i, x in enumerate([x for x in str(r["actions"]).split(" || ") if x and x != "nan"], 1):
            W.para(right, f"{i}.  {x}", width=440)
        W.note(right, "These are starting points. You know the learner's circumstances; decide "
                      "whether and how to make contact.")
        cols.pack(fill="x", pady=(6, 6))

        weekly = self.s.table("weekly")
        w = weekly[(weekly["case_id"] == case) & (weekly["week"] < week)]
        coh = self.s.table("cohort")
        peers = set(coh[(coh["code_module"] == r["code_module"]) & (coh["split"] == "train")
                        & (coh["label"] == 0)]["case_id"])
        pw = weekly[weekly["case_id"].isin(peers) & (weekly["week"] < week)]
        W.ChartPanel(a).show(C.fig_weekly_activity(w, pw.groupby("week")["total_clicks"].median()))
        if len(mine):
            W.ChartPanel(a).show(C.fig_state_probs(mine, self.k, self.names))

        dsl = int(r["days_since_last_activity"])
        W.KpiRow(a, [("Fit with core successful pathway", f"{r['dfg_fitness']:.0%}",
                      "of their steps are ones successful learners also take (not how much they study)"),
                     ("Days since last activity", f"{dsl}",
                      "no activity since the module started" if dsl >= 7 * week else f"as at week {week}"),
                     ("Assessments missed so far", *self._missed_text(r, week))])
        W.para(a, f"Early pathway: {r['early_variant']}")

        ttk.Label(a, text="Most recent study events", font=W.H3).pack(anchor="w", pady=(8, 2))
        W.para(a, "Course day counts from the module start: negative days are before the module began "
                  "(they are included in week 0).", muted=True)
        ev = self.s.table("test_events")
        ev = ev[(ev["case_id"] == case) & (ev["day"] < 7 * week)].sort_values("timestamp").tail(25).iloc[::-1]
        if ev.empty:
            W.note(a, f"No study events recorded for this learner before week {week}.")
        else:
            W.DataTable(a, [("day", "Course day", 90, W.fmt_int), ("week", "Week", 70, W.fmt_int),
                            ("activity", "Activity", 160, None), ("clicks", "Clicks", 80, W.fmt_int)],
                        height=min(8, len(ev))).load(ev)

        ttk.Label(a, text="Record a supportive contact", font=W.H3).pack(anchor="w", pady=(10, 4))
        form = ttk.Frame(a)
        act = ttk.Combobox(form, state="readonly", width=34, values=[
            "Sent a check-in message", "Phoned the learner", "Shared study plan or resources",
            "Discussed assessment options", "Referred to student support", "Decided no contact needed"])
        act.current(0)
        act.pack(side="left")
        ttk.Label(form, text="  Note:").pack(side="left")
        note_e = ttk.Entry(form, width=50)
        note_e.pack(side="left", padx=4)
        path = self.s.interventions_path

        def save():
            append_record(path, {"learner": pseudonym(case), "case_id": case, "week": week,
                                 "support_level": r["support_level"], "action": act.get(),
                                 "note": note_e.get()[:300]})
            messagebox.showinfo("Learn-Pathway", "Contact record saved.")
            self.render()
        ttk.Button(form, text="Save contact record", command=save).pack(side="left", padx=6)
        form.pack(anchor="w")
        W.para(a, "This records what you did. Learn-Pathway does not send anything to the learner. "
                  "Do not include sensitive personal information in notes.", muted=True)
        hist = read_records(path)
        if len(hist):
            hist = hist[hist["case_id"] == case].copy()
            if len(hist):
                ttk.Label(a, text="Contact history for this learner", font=W.H3).pack(
                    anchor="w", pady=(10, 4))
                when = pd.to_datetime(hist["timestamp"], errors="coerce")
                hist["when"] = [t.strftime("%d %b %Y, %H:%M") if pd.notna(t) else str(o)
                                for t, o in zip(when, hist["timestamp"])]
                hist = hist.iloc[::-1]   # newest first
                W.DataTable(a, [("when", "When", 170, None), ("week", "Week", 70, None, "center"),
                                ("action", "Action", 240, None), ("note", "Note", 400, None)],
                            height=4).load(hist)


H2_FONT = W.H2
