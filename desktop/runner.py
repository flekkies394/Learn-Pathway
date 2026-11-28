"""Run the analysis in a separate process so the window stays responsive and
the user can cancel at any time.

Messages sent back to the window through a queue:
    ("log", text)  ("progress", (fraction, step))  ("done", manifest)  ("error", text)
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import sys
import traceback

from pathways.config import load_config

from .paths import artifacts_dir, log_file, resource_root, synthetic_dir


class QueueHandler(logging.Handler):
    def __init__(self, q):
        super().__init__()
        self.q = q
        self.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record):
        try:
            self.q.put(("log", self.format(record)))
        except Exception:
            pass


def attach_queue_handler(q) -> QueueHandler:
    import pathways.pipeline  # noqa: F401  (creates the loggers)
    handler = QueueHandler(q)
    for name in list(logging.root.manager.loggerDict):
        if name.startswith("pathways"):
            lg = logging.getLogger(name)
            if not any(isinstance(h, QueueHandler) for h in lg.handlers):
                lg.addHandler(handler)
    return handler


def build_config(data_dir, use_demo: bool, quick: bool, modules: list[str],
                 state_range: tuple[int, int], formal_models: bool = True) -> dict:
    cfg = load_config(resource_root() / "config" / "config.yaml")
    cfg["paths"]["artifacts"] = str(artifacts_dir())
    cfg["paths"]["synthetic"] = str(synthetic_dir())
    cfg["paths"]["raw_data"] = str(data_dir) if data_dir else str(synthetic_dir())
    cfg["data"]["source"] = "synthetic" if use_demo else "oulad"
    cfg["data"]["modules"] = modules
    cfg["hmm"]["state_range"] = [int(state_range[0]), int(state_range[1])]
    cfg["process_mining"]["use_pm4py"] = bool(formal_models)
    if quick:
        cfg["hmm"]["n_init"] = 2
        cfg["early_detection"]["bootstrap"] = 200
        cfg["early_detection"]["random_forest"]["n_estimators"] = 100
        cfg["process_mining"]["pm4py_time_limit_seconds"] = 60
    return cfg


def _entry(cfg: dict, use_demo: bool, q) -> None:
    """Runs inside the analysis process."""
    os.environ["TQDM_DISABLE"] = "1"
    if sys.stdout is None or sys.stderr is None or getattr(sys, "frozen", False):
        fh = open(log_file(), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = fh
    try:
        from pathways.pipeline import run
        attach_queue_handler(q)
        manifest = run(cfg, force_synthetic=use_demo,
                       progress=lambda f, s: q.put(("progress", (f, s))))
        q.put(("done", manifest))
    except MemoryError:
        q.put(("error", "MemoryError: the computer ran out of memory. Close other programs, "
                        "or type a few modules (for example AAA, BBB) under 'Modules to analyse'."))
    except Exception:
        q.put(("error", traceback.format_exc()))


class AnalysisRunner:
    """Starts, monitors and cancels the analysis process."""

    def __init__(self, cfg: dict, use_demo: bool):
        ctx = mp.get_context("spawn")
        self.q = ctx.Queue()
        # not a daemon: it must be able to start its own time-limited PM4Py workers
        self.proc = ctx.Process(target=_entry, args=(cfg, use_demo, self.q), daemon=False)

    def start(self) -> None:
        self.proc.start()

    def alive(self) -> bool:
        return self.proc.is_alive()

    def exitcode(self):
        return self.proc.exitcode

    def cancel(self) -> None:
        if self.proc.is_alive():
            self.proc.terminate()
        self.proc.join(5)
