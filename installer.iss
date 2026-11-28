; =====================================================================
; Learn-Pathway installer (Inno Setup 6.3+ or 7)
;
; IMPORTANT: this script only PACKAGES the program. Build the program
; first by double-clicking BUILD_WINDOWS_EXE.bat in this folder. That
; script also runs this file for you automatically.
; =====================================================================

#define MyAppName "Learn-Pathway"
#define MyAppVersion "1.0"
#define MyAppExe "Learn-Pathway.exe"
#define BuildDir "dist\Learn-Pathway"

#if !FileExists(AddBackslash(SourcePath) + BuildDir + "\" + MyAppExe)
  #error The program has not been built yet, so there is nothing to package. Close Inno Setup and double-click BUILD_WINDOWS_EXE.bat in this folder. It builds the program and then creates the installer automatically.
#endif

[Setup]
AppId={{9A4E1C57-2B6D-4F83-A0C9-5E7B3D18F264}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher=Adefolake Mariam Olanrewaju
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=installer
OutputBaseFilename=Learn-Pathway-Setup
SetupIconFile=desktop\assets\learn-pathway.ico
UninstallDisplayIcon={app}\{#MyAppExe}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequiredOverridesAllowed=dialog

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#BuildDir}\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExe}"; Description: "Start {#MyAppName}"; Flags: nowait postinstall skipifsilent
