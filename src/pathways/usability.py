"""Dashboard evaluation instruments (RQ4, Proposal Section 3.7).

* System Usability Scale (Brooke, 1996), scored 0-100, interpreted with the
  Sauro-Lewis curved grading scale and Bangor, Kortum and Miller's (2009)
  acceptability ranges.
* Perceived usefulness / interpretability items (Chapter 2, Section 2.8:
  evaluation should extend beyond usability).
* Fallback structured heuristic evaluation (Nielsen and Molich, 1990) plus
  dashboard-specific criteria (Matcha et al., 2020a; Verbert et al., 2020;
  Khosravi et al., 2022).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SUS_ITEMS = [
    "I think that I would like to use this system frequently.",
    "I found the system unnecessarily complex.",
    "I thought the system was easy to use.",
    "I think that I would need the support of a technical person to be able to use this system.",
    "I found the various functions in this system were well integrated.",
    "I thought there was too much inconsistency in this system.",
    "I would imagine that most people would learn to use this system very quickly.",
    "I found the system very cumbersome to use.",
    "I felt very confident using the system.",
    "I needed to learn a lot of things before I could get going with this system.",
]

USEFULNESS_ITEMS = [
    ("useful", "The dashboard would help me identify learners who may need support earlier."),
    ("understand", "I understood why a learner was highlighted."),
    ("pathways", "The pathway and engagement-state views helped me understand how a learner's study was going wrong."),
    ("actionable", "The suggested actions were appropriate starting points for contacting a learner."),
    ("trust", "I would trust the information enough to use it alongside my own judgement."),
    ("appropriate", "The way learners are presented is respectful and avoids labelling them."),
]

NIELSEN_HEURISTICS = [
    ("H1", "Visibility of system status"),
    ("H2", "Match between system and the real world"),
    ("H3", "User control and freedom"),
    ("H4", "Consistency and standards"),
    ("H5", "Error prevention"),
    ("H6", "Recognition rather than recall"),
    ("H7", "Flexibility and efficiency of use"),
    ("H8", "Aesthetic and minimalist design"),
    ("H9", "Help users recognise, diagnose and recover from errors"),
    ("H10", "Help and documentation"),
]

DASHBOARD_CRITERIA = [
    ("D1", "Grounded in learning theory (self-regulated learning, engagement as a process)", "Matcha et al. (2020a)"),
    ("D2", "Supports decisions, not only data display", "Verbert et al. (2020)"),
    ("D3", "Insights are actionable (what could the tutor do next?)", "Susnjak, Ramaswami and Mathrani (2022)"),
    ("D4", "Explanations are tailored to tutors and faithful to the model", "Khosravi et al. (2022)"),
    ("D5", "Avoids harmful labelling; keeps the tutor in the decision loop", "Tzimas and Demetriadis (2021)"),
    ("D6", "Reports fairness across learner groups", "Baker and Hawn (2022)"),
]

SEVERITY = {0: "0 - Not a problem", 1: "1 - Cosmetic", 2: "2 - Minor",
            3: "3 - Major", 4: "4 - Catastrophic"}


def sus_score(responses: list[int]) -> float:
    """Standard SUS scoring. `responses` are ten answers on a 1-5 scale."""
    if len(responses) != 10 or any(r not in (1, 2, 3, 4, 5) for r in responses):
        raise ValueError("SUS needs ten answers between 1 and 5")
    total = 0
    for i, r in enumerate(responses):
        total += (r - 1) if i % 2 == 0 else (5 - r)
    return total * 2.5


_GRADES = [(84.1, "A+"), (80.8, "A"), (78.9, "A-"), (77.2, "B+"), (74.1, "B"),
           (72.6, "B-"), (71.1, "C+"), (65.0, "C"), (62.7, "C-"), (51.7, "D"), (0.0, "F")]


def sus_grade(score: float) -> dict:
    grade = next(g for cut, g in _GRADES if score >= cut)
    if score >= 85.5:
        adjective = "Excellent"
    elif score >= 71.4:
        adjective = "Good"
    elif score >= 50.9:
        adjective = "OK"
    elif score >= 35.7:
        adjective = "Poor"
    else:
        adjective = "Awful"
    accept = ("Acceptable" if score >= 70 else "Marginal" if score >= 50 else "Not acceptable")
    return {"grade": grade, "adjective": adjective, "acceptability": accept}


def mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    m = float(v.mean())
    if len(v) < 2:
        return m, float("nan"), float("nan")
    from scipy import stats
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def append_record(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now().isoformat(timespec="seconds"), **record}
    df = pd.DataFrame([record])
    df.to_csv(path, mode="a", header=not path.exists(), index=False)


def read_records(path: Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()
