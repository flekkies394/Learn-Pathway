# Learn-Pathway

**Early Detection of Ineffective Learning Pathways in Self-Paced Online Courses Using Process Mining and Hidden Markov Models**

MSc Artificial Intelligence and Computer Science dissertation software
(Adefolake Mariam Olanrewaju, LDSCI7237).

Learn-Pathway is a native Windows desktop application built on a modular, tested Python pipeline (an optional Streamlit browser dashboard offers the same analysis). It turns OULAD virtual learning environment logs into:

1. process maps of how successful and unsuccessful learners move through a course (RQ1);
2. latent weekly engagement states estimated with a hidden Markov model (RQ2);
3. early-warning models at weeks 4, 8 and 12, validated on a later cohort, compared with a clicks-only baseline and audited for fairness (RQ3);
4. a tutor workspace that explains to tutors which learners may need support and why, with built-in SUS and heuristic evaluation (RQ4).

---

## 0. Windows desktop program (no browser, no VS Code)

See **WINDOWS_DESKTOP_GUIDE.md**. In short, double-click `BUILD_WINDOWS_EXE.bat` once to
create `dist\Learn-Pathway\Learn-Pathway.exe` (and optionally `Learn-Pathway-Setup.exe`). Then
import the OULAD folder or zip inside the program and click *Run analysis*.

The browser dashboard below (Streamlit) is an alternative interface over the same analysis.

---

## 1. Run it in VS Code (step by step)

You need **Python 3.11** (3.10 or 3.12 also work) and VS Code with the Python extension.

### 1.1 Open the project
Unzip the folder, then in VS Code choose **File > Open Folder...** and select `Learn-Pathway`.
Open a terminal with **Terminal > New Terminal**.

### 1.2 Create a virtual environment and install packages

**Windows (PowerShell)**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If PowerShell blocks the activation script, run this once and try again:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux**
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

When VS Code asks, select the `.venv` interpreter (or press `Ctrl+Shift+P` > *Python: Select Interpreter*).

### 1.3 Add the data
Download OULAD from <https://analyse.kmi.open.ac.uk/open-dataset> and unzip the seven CSV files into `data/raw/`.

> No data yet? Skip this step. The pipeline then generates **synthetic demonstration data** in the OULAD format so you can see the whole system working. The dashboard labels these results clearly as not being research findings.

### 1.4 Run the analysis pipeline
```bash
python run_pipeline.py
```
Use `python run_pipeline.py --synthetic --quick` for a fast demo run (about 2 to 4 minutes). The full OULAD run takes longer, mostly for HMM model selection (K = 2 to 5, several random starts).

### 1.5 Open the dashboard on localhost
```bash
streamlit run app/Home.py
```
Your browser opens **http://localhost:8501**. If it does not, paste that address into the browser.

### 1.6 Run the tests
```bash
pytest
```

You can also do steps 1.4 to 1.6 from the **Run and Debug** panel (`Ctrl+Shift+D`), which has ready-made entries: *Run pipeline*, *Dashboard (localhost:8501)* and *Unit tests*.

---

## 2. What maps to what in the proposal

| Proposal (Section 3.8) | Code |
|---|---|
| (i) Load and validate OULAD tables | `src/pathways/data_loader.py` |
| (ii) Day-level event log, configurable tie-breaking, weekly sequences | `src/pathways/preprocessing.py` |
| (iii) Process discovery, variants, conformance (PM4Py) | `src/pathways/process_mining.py` |
| (iv) HMM training, BIC selection, Viterbi and forward decoding | `src/pathways/hmm.py` |
| (v) Leakage-safe features, temporal validation, bootstrap, fairness | `src/pathways/features.py`, `src/pathways/evaluation.py` |
| (vi) Dashboard reading stored outputs through a defined interface | `src/pathways/artifacts.py`, `app/` |
| Explanations for tutors | `src/pathways/explain.py` |
| SUS, usefulness items, heuristic evaluation | `src/pathways/usability.py`, `app/views/evaluation.py` |
| Orchestration (CRISP-DM) | `src/pathways/pipeline.py`, `run_pipeline.py` |
| Experiment settings and seeds | `config/config.yaml` |
| Unit tests (transformations, leakage, HMM, metrics, end-to-end) | `tests/` |

### Method details worth citing in your implementation chapter

- **Cohort.** One case is one learner on one module presentation. Learners who unregistered on or before day 0 are excluded. Events and weeks after withdrawal are treated as the end of the sequence, not as inactivity.
- **Event log.** Each case-day's distinct activity groups become events. Within-day order follows `event_log.tie_breaking` (canonical, clicks_desc or random). `run_sensitivity` rebuilds the log under each rule and compares edge overlap, edge-frequency rank correlation, the conformance gap and early-variant changes.
- **Process mining.**
  - Directly-follows graphs, collapsed early-pathway variants and activity motifs ranked by module-adjusted lift.
  - Conformance uses three measures: core-pathway DFG fitness, stochastic conformance (1 minus the total-variation distance between edge-frequency distributions), and, with PM4Py, Inductive Miner (infrequent) Petri nets with token-replay fitness and precision on a seeded sample.
  - The intended course structure is reconstructed from `vle.week_from` and assessment dates.
- **HMM.**
  - Gaussian, diagonal covariance, on weekly log1p clicks per activity group plus active days. It is fitted with hmmlearn, with a NumPy Baum-Welch fallback.
  - Fitted on 2013 presentations only, for K = 2 to 8 with several random starts per K. The rule `bic_elbow` picks the smallest K after which BIC improves by less than 2% (set `selection: bic` for pure BIC).
  - States are ordered by engagement and labelled from their emission profiles.
  - Viterbi decoding is used for description. Forward filtering (data up to week t only) is used for early detection.
- **Early detection.**
  - Features at weeks 4, 8 and 12 use only days before 7c. Only learners still registered at the cutoff are scored.
  - Process references (core pathway, edge distribution, log-odds, variant risk) are built separately for each module. Training learners get out-of-fold references.
  - Four feature sets (baseline, +process, +HMM, hybrid), each with logistic regression and random forest.
  - Train on 2013, test on 2014. The threshold is chosen on training out-of-fold predictions for 75% recall.
  - Results include 95% bootstrap CIs and paired-bootstrap differences versus the baseline.
- **Fairness.** Slicing analysis by gender, age band, IMD band and disability: recall, false positive rate, AUC and flag rate per group, plus a recall-ratio check (0.8 tolerance).
- **Explanations.** For the logistic model, each feature's contribution is coefficient × standardised value, which is exact. The strongest contributions are turned into sentences comparing the learner with successful peers on the same module, plus a suggested action.

---

## 3. Project layout
```
Learn-Pathway/
  run_pipeline.py           command-line entry point
  config/config.yaml        all experiment settings
  data/raw/                 put the OULAD CSV files here
  src/pathways/             the analytical pipeline (importable package)
  app/Home.py               dashboard entry point (streamlit run app/Home.py)
  app/views/                one file per dashboard page
  artifacts/                pipeline outputs read by the dashboard (generated)
  tests/                    pytest unit and integration tests
  .vscode/                  launch and test settings for VS Code
```

## 4. Troubleshooting

- **`ModuleNotFoundError`**: the virtual environment is not active. Activate it (step 1.2) and make sure VS Code uses `.venv`.
- **"No analysis results yet" in the dashboard**: run `python run_pipeline.py` first, then refresh the browser.
- **Port 8501 in use**: `streamlit run app/Home.py --server.port 8502`.
- **PM4Py or hmmlearn fails to install**: the pipeline still runs. It falls back to the DFG measures and to the built-in NumPy HMM, and logs a warning. Try Python 3.11 for the smoothest install.
- **Memory on the full OULAD**: `studentVle.csv` is streamed in chunks. On a machine with under 8 GB of RAM, lower `data.chunksize` or analyse a subset with `data.modules: [AAA, BBB]`.
- **Graphviz**: not required. All process maps and Petri nets are drawn with Plotly.

## 5. Ethics
OULAD is public, anonymised data (CC-BY). Do not attempt re-identification. Do not redistribute the raw data. Collect questionnaire responses only after ethics approval and with consent. Dashboard outputs are prompts for supportive tutor contact, never automated decisions about learners.
