# Learn-Pathway Desktop for Windows 10 / 11 (64-bit)

A normal Windows program: its own window, no browser, no localhost, no VS Code.
Users import the OULAD CSV files (a folder or the downloaded .zip), click
**Run analysis**, and every screen fills in. All processing stays on the computer.

> **About "16-bit":** Windows 10 cannot run 16-bit programs on its 64-bit edition, and
> no modern data-science library exists for 16-bit. Learn-Pathway is built for
> **64-bit Windows 10 and 11**, which is almost every Windows 10 PC.

---

## How the pieces fit together

```
BUILD_WINDOWS_EXE.bat  ->  dist\Learn-Pathway\Learn-Pathway.exe   (PyInstaller builds the program)
                       ->  installer\Learn-Pathway-Setup.exe     (Inno Setup packages it)
```

**Inno Setup cannot build the program. It only packages it.** That is why opening
`installer.iss` on its own gives *"No files found matching ...dist\Learn-Pathway\\*"*.
The build script runs both steps in the right order.

## A. Build the installer (once, on your PC)

0. Uninstall any earlier test version (**PathwayLens** or **FlekkyLearningPathway**) in
   *Settings > Apps*. Learn-Pathway replaces them.

1. **Extract the zip.** Right-click `Learn-Pathway.zip`, choose *Extract All...*, and open
   the extracted `Learn-Pathway` folder. A short path such as `C:\Learn-Pathway` is best.
2. **Double-click `BUILD_WINDOWS_EXE.bat`.** It works through six steps:
   1. It finds Python 3.10, 3.11 or 3.12 (64-bit). If none is found, it installs
      Python 3.11 automatically through `winget`, which comes with Windows 10/11.
   2. It creates a private build environment (`.venv-build`).
   3. It installs the libraries. This is the slow part and needs internet.
   4. It checks that every Learn-Pathway module loads.
   5. It builds `dist\Learn-Pathway\Learn-Pathway.exe`.
   6. It runs Inno Setup (version 6 or 7) to create `installer\Learn-Pathway-Setup.exe`.
3. When it shows **ALL DONE**, the `installer` folder opens. **Learn-Pathway-Setup.exe**
   is the file to install or share.

The whole build takes about 15 to 30 minutes. If Python had to be installed and the
script stops at step 1, close the window and double-click the script again.

## B. Install and use

1. Run **Learn-Pathway-Setup.exe**. Windows may say *"Windows protected your PC"*.
   This is normal for programs without a paid signing certificate. Click
   **More info**, then **Run anyway**.
2. Open **Learn-Pathway** from the Start menu or the desktop.
3. On the **Import data and run** screen:
   1. Click **Choose Data** and select the downloaded .zip file, or open the data folder and
      select any one of its CSV files. (The Open University Learning Analytics Dataset is
      available from <https://analyse.kmi.open.ac.uk/open-dataset>.)
   2. The table shows each of the seven files as OK, Missing or Wrong columns.
   3. Click **Run analysis**. A progress bar, the current step, the elapsed time and a
      **Cancel** button are shown. The full dataset takes roughly 5 to 15 minutes; untick
      *Include formal process models* or tick *Quick run* for an even faster check.
      Cancelling never deletes your previous results.
4. When it finishes, the Overview opens. Use the left-hand menu for the tutor workspace,
   RQ1 to RQ4, the fairness audit, the SUS questionnaire and evaluation forms,
   and **Data and method > Export results workbook (.xlsx)**.

Results are saved in `%LOCALAPPDATA%\Learn-Pathway` and reopen automatically.
No OULAD yet? Tick *use synthetic demonstration data*. Those numbers are not research findings.

## Troubleshooting

| What you see | What to do |
|---|---|
| Inno Setup: *No files found matching ...dist\Learn-Pathway\\** | Don't compile installer.iss directly. Double-click BUILD_WINDOWS_EXE.bat instead; it runs Inno Setup itself after building. |
| Inno Setup: *The program has not been built yet...* | Same as above. |
| *This file must be run from the unzipped Learn-Pathway folder* | You opened the .bat inside the zip. Extract the zip first. |
| Build stops at step 1 (Python) | Install "Python 3.11, Windows installer (64-bit)" from python.org, tick **Add python.exe to PATH**, then run the .bat again. |
| Build stops at step 3 (libraries) | Check the internet connection and run the .bat again; it continues where it left off. |
| Build stops at step 4 or 5 | Scroll up to the first line with "Error" and send a screenshot. |
| *PM4Py could not be installed* | This is fine. The program works without it, using DFG-based process measures. |
| The analysis stops inside the program | The message box gives the reason. The full log is in `%LOCALAPPDATA%\Learn-Pathway\learn-pathway.log`. |
| Low memory (under 8 GB) | Type a few modules, for example `AAA, BBB`, in *Modules to analyse*. |
| *Could not open this page: expected integer...* | Fixed in this version. It was caused by a fractional font size, which Windows Tk rejects. |
