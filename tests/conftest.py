"""Shared test fixtures: a small synthetic OULAD dataset built once per session."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))

from pathways.config import load_config  # noqa: E402
from pathways.data_loader import load_oulad  # noqa: E402
from pathways.preprocessing import (assessment_events, build_cohort, build_event_log,  # noqa: E402
                                    build_weekly_sequences, daily_with_cases)
from pathways.synthetic import generate  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["hmm"]["state_range"] = [2, 3]
    c["hmm"]["n_init"] = 1
    c["hmm"]["backend"] = "numpy"
    c["early_detection"]["bootstrap"] = 50
    return c


@pytest.fixture(scope="session")
def small_data(tmp_path_factory, cfg):
    d = tmp_path_factory.mktemp("oulad")
    generate(d, n_students=480, modules=["AAA", "BBB"],
             presentations=["2013B", "2013J", "2014B", "2014J"], seed=7)
    data = load_oulad(d, cfg)
    cohort, _ = build_cohort(data.student_info, data.registration, data.courses, cfg)
    daily = daily_with_cases(data.daily, cohort)
    aev = assessment_events(data.student_assessment, data.assessments, cohort)
    events = build_event_log(daily, aev, cohort, cfg)
    weekly = build_weekly_sequences(daily, cohort, cfg)
    return {"dir": d, "data": data, "cohort": cohort, "daily": daily,
            "assess": aev, "events": events, "weekly": weekly}
