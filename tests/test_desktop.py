"""Desktop application: OULAD import checks and chart rendering (no display needed)."""
import zipfile

import matplotlib
import pytest

matplotlib.use("Agg")


def test_import_folder_and_zip(small_data, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    from desktop.importer import check_source
    checks, folder = check_source(small_data["dir"])
    assert folder is not None and all(c.status == "OK" for c in checks)
    zp = tmp_path / "oulad.zip"
    with zipfile.ZipFile(zp, "w") as z:
        for f in small_data["dir"].glob("*.csv"):
            z.write(f, f"anonymisedData/{f.name}")
    checks, folder = check_source(zp)
    assert folder is not None and (folder / "studentVle.csv").exists()


def test_import_reports_missing_and_wrong_files(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    from desktop.importer import check_source
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "courses.csv").write_text("wrong,header\n1,2\n")
    checks, folder = check_source(tmp_path / "data")
    status = {c.table: c.status for c in checks}
    assert folder is None
    assert status["courses"] == "Wrong columns" and status["studentVle"] == "Missing"


def test_charts_render(small_data):
    import pandas as pd
    from desktop import charts as C
    from pathways import process_mining as pm
    ev = small_data["events"]
    lab = small_data["cohort"].set_index("case_id")["label"]
    e_s = pm.directly_follows(ev[ev["case_id"].map(lab) == 0])
    e_u = pm.directly_follows(ev[ev["case_id"].map(lab) == 1])
    figs = [C.fig_dfg_pair(e_s, e_u), C.fig_framework(),
            C.fig_hbar(["a very long label " * 4, "b"], [0.2, -0.1], "t", "x"),
            C.fig_sus(pd.DataFrame({"sus_score": [70, 80], "role": ["Tutor", "Tutor"]}), 75)]
    for f in figs:
        f.savefig(__import__("io").BytesIO(), format="png")


def test_runner_config(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from desktop.runner import build_config
    cfg = build_config(tmp_path, False, True, ["AAA"], (3, 5))
    assert cfg["data"]["source"] == "oulad" and cfg["data"]["modules"] == ["AAA"]
    assert cfg["hmm"]["state_range"] == [3, 5] and "Learn-Pathway" in cfg["paths"]["artifacts"]
