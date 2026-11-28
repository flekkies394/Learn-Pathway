"""Run the full Learn-Pathway analytical pipeline.

Usage (from the project root, inside your virtual environment):
    python run_pipeline.py                      # uses config/config.yaml
    python run_pipeline.py --synthetic          # force synthetic demo data
    python run_pipeline.py --config my.yaml     # alternative configuration
    python run_pipeline.py --quick              # faster settings for a smoke test
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pathways.config import load_config  # noqa: E402
from pathways.pipeline import run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to a YAML config file")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic demo data")
    ap.add_argument("--quick", action="store_true",
                    help="reduced HMM search and bootstrap for a fast smoke test")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.quick:
        cfg["hmm"]["state_range"] = [3, 4]
        cfg["hmm"]["n_init"] = 2
        cfg["early_detection"]["bootstrap"] = 200
        cfg["early_detection"]["random_forest"]["n_estimators"] = 100
    manifest = run(cfg, force_synthetic=args.synthetic)
    print("\nDone. Data source:", manifest["data_source"])
    print("AUC by cutoff week (dashboard model):")
    for week, row in manifest["auc_by_cutoff"].items():
        print(f"  week {week}: " + ", ".join(f"{k}={v:.3f}" for k, v in row.items()))
    print("\nNext: streamlit run app/Home.py")


if __name__ == "__main__":
    main()
