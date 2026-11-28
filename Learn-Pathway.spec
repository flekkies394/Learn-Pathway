# -*- mode: python ; coding: utf-8 -*-
# PyInstaller recipe for Learn-Pathway.exe (run by BUILD_WINDOWS_EXE.bat)
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules

ROOT = os.path.abspath(SPECPATH)
sys.path[:0] = [os.path.join(ROOT, "src"), ROOT]

datas = [
    (os.path.join(ROOT, "config", "config.yaml"), "config"),
    (os.path.join(ROOT, "desktop", "assets"), os.path.join("desktop", "assets")),
]
binaries = []
hiddenimports = []

# hmmlearn has a compiled extension; pm4py is optional and only bundled if installed.
for pkg in ("hmmlearn", "pm4py"):
    try:
        __import__(pkg)
    except Exception:
        print(f"[Learn-Pathway] {pkg} not installed - building without it")
        continue
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

hiddenimports += collect_submodules("pathways") + collect_submodules("desktop")
hiddenimports += ["openpyxl", "matplotlib.backends.backend_tkagg", "sklearn.cluster",
                  "sklearn.ensemble", "sklearn.linear_model", "scipy.special", "scipy.stats"]

a = Analysis(
    [os.path.join(ROOT, "Learn-Pathway.pyw")],
    pathex=[os.path.join(ROOT, "src"), ROOT],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["streamlit", "plotly", "pytest", "IPython", "notebook", "jupyter", "PyQt5", "PySide6"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="Learn-Pathway",
    icon=os.path.join(ROOT, "desktop", "assets", "learn-pathway.ico"),
    console=False,
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Learn-Pathway", upx=False)
