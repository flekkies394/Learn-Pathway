"""Synthetic data in the exact OULAD schema (demo and testing only).

The generator lets the full pipeline and dashboard run before the real
OULAD files are in place, and gives the unit tests realistic inputs. It
contains NO real learners and its results are NOT research findings.

Behavioural model
-----------------
Each learner moves weekly between five latent engagement regimes
(intensive, steady, assessment-focused, sporadic, disengaged) according to
a learner-specific Markov chain whose drift depends on a latent
'self-regulation' trait. Regimes drive daily activity probability, the
mix of VLE activity types, click volumes and assessment behaviour.
Prolonged disengagement leads to withdrawal; scores drive Pass / Fail /
Distinction. This mirrors the theory reviewed in Chapter 2 (engagement as
a temporal, partly latent process).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import get_logger

log = get_logger("pathways.synthetic")

TYPES = {
    "Homepage": ["homepage"],
    "Content": ["oucontent", "resource", "url", "subpage", "page", "glossary", "folder"],
    "Quiz": ["quiz", "externalquiz", "questionnaire"],
    "Forum": ["forumng"],
    "Collaboration": ["ouwiki", "oucollaborate"],
}
SITES_PER_TYPE = {"homepage": 1, "oucontent": 40, "resource": 25, "url": 12, "subpage": 15,
                  "page": 4, "glossary": 2, "folder": 2, "quiz": 10, "externalquiz": 3,
                  "questionnaire": 2, "forumng": 6, "ouwiki": 2, "oucollaborate": 2}
GROUPS = ["Content", "Quiz", "Forum", "Collaboration"]

# regime parameters: 0 intensive, 1 steady, 2 assessment-focused, 3 sporadic, 4 disengaged
P_ACTIVE = np.array([0.72, 0.48, 0.26, 0.15, 0.02])
VISITS = np.array([5.0, 3.5, 3.0, 2.0, 1.2])
GROUP_W = np.array([
    [0.50, 0.15, 0.25, 0.10],
    [0.62, 0.18, 0.15, 0.05],
    [0.38, 0.52, 0.07, 0.03],
    [0.72, 0.12, 0.13, 0.03],
    [0.85, 0.05, 0.08, 0.02],
])
CLICK_LAM = np.array([4.0, 3.0, 3.0, 2.0, 1.2])
SUBMIT_P = np.array([0.99, 0.95, 0.96, 0.62, 0.12])
STATE_VALUE = np.array([1.0, 0.65, 0.5, 0.1, -0.6])

MODULE_PROFILE = {  # difficulty shift, has CMA, n TMA, has exam
    "AAA": (0.3, False, 5, True), "BBB": (0.0, True, 5, True),
    "CCC": (-0.3, True, 4, True), "DDD": (-0.15, False, 6, True),
    "EEE": (0.2, False, 4, True), "FFF": (-0.1, True, 5, True),
    "GGG": (0.1, True, 3, False),
}


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def generate(out_dir: Path, n_students: int = 4000, modules: list[str] | None = None,
             presentations: list[str] | None = None, seed: int = 42) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    modules = modules or ["AAA", "BBB", "CCC", "DDD"]
    presentations = presentations or ["2013B", "2013J", "2014B", "2014J"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    courses, assessments, vle, info, reg, sassess, svle = [], [], [], [], [], [], []
    next_site, next_assess, next_student = 520_000, 1_750, 10_000
    n_per = max(20, n_students // (len(modules) * len(presentations)))

    for mod in modules:
        diff, has_cma, n_tma, has_exam = MODULE_PROFILE.get(mod, (0.0, False, 5, True))
        for pres in presentations:
            year = int(pres[:4])
            length = int(rng.choice([234, 240, 241]) if pres.endswith("B")
                         else rng.choice([262, 268, 269]))
            courses.append({"code_module": mod, "code_presentation": pres,
                            "module_presentation_length": length})
            n_weeks = length // 7 + 1

            # ---- VLE sites
            sites_by_group: dict[str, np.ndarray] = {}
            for grp, types in TYPES.items():
                ids = []
                for t in types:
                    for _ in range(SITES_PER_TYPE[t]):
                        planned = rng.random() < (0.45 if t in ("oucontent", "quiz", "subpage") else 0.05)
                        wf = int(rng.integers(0, n_weeks - 1)) if planned else np.nan
                        vle.append({"id_site": next_site, "code_module": mod,
                                    "code_presentation": pres, "activity_type": t,
                                    "week_from": wf, "week_to": (wf + 1) if planned else np.nan})
                        ids.append(next_site)
                        next_site += 1
                sites_by_group[grp] = np.array(ids)

            # ---- assessments
            due = []
            gap = (length - 40) / n_tma
            for i in range(n_tma):
                d = int(18 + i * gap)
                assessments.append({"code_module": mod, "code_presentation": pres,
                                    "id_assessment": next_assess, "assessment_type": "TMA",
                                    "date": d, "weight": round(100 / n_tma, 1)})
                due.append((next_assess, d, "TMA"))
                next_assess += 1
            if has_cma:
                for i in range(3):
                    d = int(30 + i * (length - 60) / 3)
                    assessments.append({"code_module": mod, "code_presentation": pres,
                                        "id_assessment": next_assess, "assessment_type": "CMA",
                                        "date": d, "weight": 0.0})
                    due.append((next_assess, d, "CMA"))
                    next_assess += 1
            if has_exam:
                assessments.append({"code_module": mod, "code_presentation": pres,
                                    "id_assessment": next_assess, "assessment_type": "Exam",
                                    "date": length - 3, "weight": 100.0})
                due.append((next_assess, length - 3, "Exam"))
                next_assess += 1
            due_days = np.array([d for _, d, t in due if t != "Exam"])

            # ---- learners
            n = int(n_per * rng.uniform(0.85, 1.15))
            sid = np.arange(next_student, next_student + n)
            next_student += n
            gender = rng.choice(["M", "F"], n, p=[0.55, 0.45])
            age = rng.choice(["0-35", "35-55", "55<="], n, p=[0.70, 0.29, 0.01])
            imd_bands = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%", "50-60%",
                         "60-70%", "70-80%", "80-90%", "90-100%"]
            imd_idx = rng.integers(0, 10, n)
            imd = np.array(imd_bands, dtype=object)[imd_idx]
            imd[rng.random(n) < 0.03] = np.nan
            edu = rng.choice(["Lower Than A Level", "A Level or Equivalent",
                              "HE Qualification", "Post Graduate Qualification",
                              "No Formal quals"], n, p=[0.40, 0.43, 0.145, 0.01, 0.015])
            disab = rng.choice(["N", "Y"], n, p=[0.9, 0.1])
            region = rng.choice(["Scotland", "London Region", "North Western Region",
                                 "South Region", "Wales", "East Anglian Region",
                                 "West Midlands Region", "South East Region"], n)
            prev = rng.choice([0, 1, 2], n, p=[0.87, 0.11, 0.02])
            credits = rng.choice([60, 90, 120, 150], n, p=[0.6, 0.15, 0.2, 0.05])
            edu_eff = pd.Series(edu).map({"Lower Than A Level": -0.15, "A Level or Equivalent": 0.05,
                                          "HE Qualification": 0.25, "Post Graduate Qualification": 0.35,
                                          "No Formal quals": -0.3}).to_numpy()
            trait = (rng.normal(0, 1, n) + edu_eff + 0.025 * (imd_idx - 4.5)
                     - 0.1 * (credits > 90) - 0.15 * prev + diff - (0.05 if year == 2014 else 0))

            # learner-specific weekly Markov chains over 5 regimes
            base = np.array([[.78, .12, .05, .04, .01], [.10, .72, .08, .08, .02],
                             [.05, .12, .70, .10, .03], [.03, .10, .07, .66, .14],
                             [.03, .06, .06, .15, .70]])
            sig = 1 / (1 + np.exp(-trait))
            trans = np.repeat(base[None], n, axis=0)
            down = (1 - sig) * 0.07
            up = sig * 0.12
            for s in range(5):
                trans[:, s, 4] += down * (1 if s >= 2 else 0.4)
                trans[:, s, 0] += up * (1 if s <= 2 else 0.5)
            trans /= trans.sum(axis=2, keepdims=True)
            start_logits = np.stack([trait, 0.6 + 0 * trait, 0.2 + 0 * trait,
                                     -0.2 - 0.6 * trait, -1.8 - 0.8 * trait], axis=1)
            state = np.array([rng.choice(5, p=p) for p in _softmax(start_logits)])
            states = np.zeros((n, n_weeks), dtype=int)
            withdrawn_day = np.full(n, np.nan)
            pre_unreg = rng.random(n) < 0.03
            withdrawn_day[pre_unreg] = -rng.integers(1, 30, pre_unreg.sum())
            run = np.zeros(n, dtype=int)
            for w in range(n_weeks):
                states[:, w] = state
                run = np.where(state == 4, run + 1, 0)
                alive = np.isnan(withdrawn_day)
                quit_ = alive & (((run >= 3) & (rng.random(n) < 0.12)) | (rng.random(n) < 0.002))
                withdrawn_day[quit_] = w * 7 + rng.integers(0, 7, quit_.sum())
                u = rng.random(n)[:, None]
                cum = trans[np.arange(n), state].cumsum(axis=1)
                state = (u > cum).sum(axis=1).clip(0, 4)

            # ---- daily activity
            days = np.arange(-10, length + 1)
            wk = np.clip(days, 0, None) // 7
            wk = np.minimum(wk, n_weeks - 1)
            st_day = states[:, wk]
            p_act = P_ACTIVE[st_day]
            near = np.zeros(len(days), dtype=bool)
            for d in due_days:
                near |= (days >= d - 6) & (days <= d)
            p_act = np.where((st_day == 2) & near[None, :], 0.85, p_act)
            p_act = np.where(days[None, :] < 0, p_act * 0.25, p_act)
            if year == 2014:
                p_act *= 0.97
            alive_mask = np.isnan(withdrawn_day)[:, None] | (days[None, :] <= withdrawn_day[:, None])
            alive_mask &= ~(pre_unreg[:, None])
            active = (rng.random(p_act.shape) < p_act) & alive_mask
            li, di = np.nonzero(active)
            s_act = st_day[li, di]
            # homepage visit on every active day
            hp_clicks = 1 + rng.poisson(1.5, len(li))
            rows = [pd.DataFrame({"id_student": sid[li], "id_site": sites_by_group["Homepage"][0],
                                  "date": days[di], "sum_click": hp_clicks})]
            n_vis = rng.poisson(VISITS[s_act] - 1).clip(0, None)
            rep = np.repeat(np.arange(len(li)), n_vis)
            s_rep = s_act[rep]
            cumw = GROUP_W.cumsum(axis=1)[s_rep]
            g_idx = (rng.random(len(rep))[:, None] > cumw).sum(axis=1).clip(0, len(GROUPS) - 1)
            for gi, gname in enumerate(GROUPS):
                sel = g_idx == gi
                pool = sites_by_group[gname]
                lam = CLICK_LAM[s_rep[sel]] * (1.4 if gname == "Quiz" else 1.0)
                rows.append(pd.DataFrame({
                    "id_student": sid[li[rep[sel]]],
                    "id_site": pool[rng.integers(0, len(pool), sel.sum())],
                    "date": days[di[rep[sel]]],
                    "sum_click": 1 + rng.poisson(lam)}))
            day_rows = pd.concat(rows, ignore_index=True)
            day_rows = day_rows.groupby(["id_student", "id_site", "date"], as_index=False)["sum_click"].sum()
            day_rows.insert(0, "code_presentation", pres)
            day_rows.insert(0, "code_module", mod)
            svle.append(day_rows)

            # ---- assessments and outcomes
            eng_cum = np.cumsum(STATE_VALUE[states], axis=1) / np.arange(1, n_weeks + 1)
            tma_scores, missed = [], np.zeros(n)
            exam_score = np.full(n, np.nan)
            for aid, d, atype in due:
                w = min(d // 7, n_weeks - 1)
                alive = np.isnan(withdrawn_day) | (withdrawn_day > d)
                alive &= ~pre_unreg
                p_sub = SUBMIT_P[states[:, w]]
                sub = alive & (rng.random(n) < p_sub)
                delay = np.clip(np.round(rng.normal(-3, 3, n)), -14, 21)
                delay[states[:, w] == 3] += rng.integers(0, 6, (states[:, w] == 3).sum())
                score = np.clip(rng.normal(52 + 22 * eng_cum[:, w] + 6 * trait, 11, n), 0, 100)
                if atype == "Exam":
                    exam_score = np.where(sub, score - 4, np.nan)
                elif atype == "TMA":
                    tma_scores.append(np.where(sub, score, 0.0))
                    missed += (~sub & alive)
                for i in np.flatnonzero(sub):
                    sassess.append({"id_assessment": aid, "id_student": int(sid[i]),
                                    "date_submitted": int(d + delay[i]),
                                    "is_banked": 0, "score": round(float(score[i]))})
            cw = np.mean(tma_scores, axis=0) if tma_scores else np.full(n, 60.0)
            overall = np.where(np.isnan(exam_score), cw, 0.5 * cw + 0.5 * np.nan_to_num(exam_score))
            result = np.where(overall >= 71, "Distinction", np.where(overall >= 48, "Pass", "Fail"))
            result = np.where(missed > n_tma / 2, "Fail", result)
            result = np.where(~np.isnan(withdrawn_day), "Withdrawn", result).astype(object)

            for i in range(n):
                info.append({"code_module": mod, "code_presentation": pres,
                             "id_student": int(sid[i]), "gender": gender[i],
                             "region": region[i], "highest_education": edu[i],
                             "imd_band": imd[i], "age_band": age[i],
                             "num_of_prev_attempts": int(prev[i]),
                             "studied_credits": int(credits[i]), "disability": disab[i],
                             "final_result": result[i]})
                reg.append({"code_module": mod, "code_presentation": pres,
                            "id_student": int(sid[i]),
                            "date_registration": int(-rng.integers(10, 150)),
                            "date_unregistration": (np.nan if np.isnan(withdrawn_day[i])
                                                    else int(withdrawn_day[i]))})

    tables = {
        "courses": pd.DataFrame(courses), "assessments": pd.DataFrame(assessments),
        "vle": pd.DataFrame(vle), "studentInfo": pd.DataFrame(info),
        "studentRegistration": pd.DataFrame(reg),
        "studentAssessment": pd.DataFrame(sassess),
        "studentVle": pd.concat(svle, ignore_index=True),
    }
    counts = {}
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, na_rep="")
        counts[name] = len(df)
    (out_dir / "SYNTHETIC_DATA.txt").write_text(
        "These CSV files were generated by Learn-Pathway (synthetic.py).\n"
        "They follow the required data format but contain NO real learners.\n"
        "Use Choose Data with the real data files to produce research results.\n",
        encoding="utf-8")
    return counts


def is_synthetic(raw_dir: Path) -> bool:
    return (Path(raw_dir) / "SYNTHETIC_DATA.txt").exists()
