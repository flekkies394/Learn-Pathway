"""SUS scoring and a full end-to-end pipeline run on small synthetic data."""
import json

import pytest

from pathways.usability import sus_grade, sus_score


def test_sus_scoring_reference_values():
    assert sus_score([3] * 10) == 50.0
    assert sus_score([5, 1] * 5) == 100.0
    assert sus_score([1, 5] * 5) == 0.0
    assert sus_grade(85.0)["grade"] == "A+"
    assert sus_grade(68.0)["acceptability"] == "Marginal"
    with pytest.raises(ValueError):
        sus_score([3] * 9)


def test_pipeline_end_to_end(tmp_path, small_data, cfg):
    from pathways import pipeline
    from pathways.artifacts import ArtifactStore
    c = json.loads(json.dumps({k: v for k, v in cfg.items()}))
    c["paths"]["artifacts"] = str(tmp_path / "artifacts")
    c["paths"]["raw_data"] = str(small_data["dir"])
    c["data"]["source"] = "oulad"
    c["early_detection"]["models"] = ["logistic_regression"]
    # the small synthetic set is flagged as synthetic; treat it as OULAD for the test
    flag = small_data["dir"] / "SYNTHETIC_DATA.txt"
    text = flag.read_text()
    flag.unlink()
    try:
        m = pipeline.run(c)
    finally:
        flag.write_text(text)
    store = ArtifactStore(tmp_path / "artifacts")
    assert store.ready() and m["n_cases"] > 0
    for name in ("metrics", "support_list", "subgroups", "states", "dfg", "conformance"):
        assert len(store.table(name)) > 0, name
    sl = store.table("support_list")
    assert set(sl["support_level"]) <= {"Priority contact", "Check in", "No action indicated"}
    assert sl["reasons"].str.len().gt(0).all()
