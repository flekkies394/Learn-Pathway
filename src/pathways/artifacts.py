"""Read-only interface between the pipeline outputs and the dashboard.

The dashboard only ever reads stored results through this class
(Proposal Section 3.8, component vi); it never refits a model.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import PROJECT_ROOT
from .utils import load_json, load_table, table_exists

TABLES = {
    "validation": "data/validation_report", "cohort": "data/cohort",
    "exclusions": "data/exclusions", "events": "data/event_log", "weekly": "data/weekly",
    "sensitivity": "data/ordering_sensitivity",
    "dfg": "process/dfg_edges", "activity_profile": "process/activity_profile",
    "variants": "process/variants", "conformance": "process/conformance",
    "intended": "process/intended_structure", "activity_motifs": "process/activity_motifs",
    "hmm_selection": "hmm/selection", "states": "hmm/states",
    "state_distribution": "hmm/state_distribution",
    "transitions": "hmm/transitions_by_outcome", "trajectories": "hmm/trajectory_clusters",
    "cluster_summary": "hmm/cluster_summary", "state_motifs": "hmm/state_motifs",
    "state_flows": "hmm/state_flows", "state_dfg": "hmm/state_dfg",
    "state_mix": "hmm/state_activity_mix", "emissions": "hmm/emissions",
    "metrics": "detection/metrics", "predictions": "detection/predictions",
    "roc": "detection/roc", "importance": "detection/importance",
    "comparisons": "detection/comparisons", "support_list": "detection/support_list",
    "peer_reference": "detection/peer_reference", "test_events": "detection/test_events",
    "subgroups": "fairness/subgroup_metrics", "disparity": "fairness/disparity",
}


class ArtifactStore:
    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else PROJECT_ROOT / "artifacts"

    # -- status -----------------------------------------------------------
    def ready(self) -> bool:
        return (self.root / "manifest.json").exists()

    def manifest(self) -> dict:
        return load_json(self.root / "manifest.json")

    def hmm(self) -> dict:
        return load_json(self.root / "hmm" / "model.json")

    def process_models(self) -> dict:
        p = self.root / "process" / "models.json"
        return load_json(p) if p.exists() else {}

    def has(self, name: str) -> bool:
        return table_exists(self.root / TABLES[name])

    # -- tables -------------------------------------------------------------
    def table(self, name: str) -> pd.DataFrame:
        return _load(str(self.root / TABLES[name]), self._stamp())

    def features(self, cutoff: int) -> pd.DataFrame:
        return _load(str(self.root / "detection" / f"features_w{cutoff}"), self._stamp())

    def online_states(self, cutoff: int) -> pd.DataFrame:
        return _load(str(self.root / "detection" / f"online_states_w{cutoff}"), self._stamp())

    def feature_sets(self, cutoff: int) -> dict:
        return load_json(self.root / "detection" / f"feature_sets_w{cutoff}.json")

    # -- dashboard-written records -------------------------------------------
    @property
    def evaluation_dir(self) -> Path:
        return self.root / "evaluation"

    @property
    def interventions_path(self) -> Path:
        return self.root / "interventions" / "interventions.csv"

    def _stamp(self) -> float:
        m = self.root / "manifest.json"
        return m.stat().st_mtime if m.exists() else 0.0


@lru_cache(maxsize=64)
def _load(path: str, stamp: float) -> pd.DataFrame:
    return load_table(Path(path))
