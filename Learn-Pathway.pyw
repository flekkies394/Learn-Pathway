"""Learn-Pathway Desktop - double-click to start (or run: python Learn-Pathway.pyw).

When packaged with PyInstaller this becomes Learn-Pathway.exe.
"""
import multiprocessing
import os
import sys
from pathlib import Path


def _prepare():
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    for p in (base / "src", base):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    # A windowed .exe has no console: send output to a log file instead.
    from desktop.paths import log_file
    if sys.stdout is None or sys.stderr is None or getattr(sys, "frozen", False):
        fh = open(log_file(), "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stdout or fh
        sys.stderr = sys.stderr or fh
        if getattr(sys, "frozen", False):
            sys.stdout = sys.stderr = fh
    os.environ.setdefault("TQDM_DISABLE", "1")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    _prepare()
    from desktop.app import main
    main()
