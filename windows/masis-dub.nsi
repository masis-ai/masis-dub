; Windows setup for masis-dub. Build (on any OS with NSIS):  makensis windows/masis-dub.nsi
; Installs per user (no admin): Python env + masis-dub in %LOCALAPPDATA%\MasisDub, a "Masis Dub" desktop icon you drop a
; video on, a Send To entry, the `masis-dub` command, and optionally the translation API keys.

Unicode true
!define VERSION "0.2.0"
Name "Masis Dub ${VERSION}"
OutFile "masis-dub-setup-${VERSION}.exe"
InstallDir "$LOCALAPPDATA\MasisDub"
RequestExecutionLevel user
ShowInstDetails show
ShowUninstDetails show
SetCompressor /SOLID lzma

!include MUI2.nsh
!include nsDialogs.nsh
!include LogicLib.nsh
!include WinMessages.nsh

!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TITLE "Masis Dub ${VERSION}"
!define MUI_WELCOMEPAGE_TEXT "Dub a video into another language, in the original voices, on this PC.$\r$\n$\r$\nSetup downloads Python, PyTorch and the rest (about 3 GB, more with an NVIDIA GPU). The voice models (about 6 GB) download the first time you dub a video.$\r$\n$\r$\nAn NVIDIA graphics card is strongly recommended; without one it works, but slowly."
!define MUI_FINISHPAGE_TITLE "Masis Dub is installed"
!define MUI_FINISHPAGE_TEXT "To dub a video, drag it onto the Masis Dub icon on your desktop (or right-click it > Send to > Masis Dub) and type the language.$\r$\n$\r$\nIn a terminal: masis-dub VIDEO --lang es"
!define MUI_FINISHPAGE_SHOWREADME "$INSTDIR\src\README.md"
!define MUI_FINISHPAGE_SHOWREADME_TEXT "Show the README"
!define MUI_FINISHPAGE_SHOWREADME_NOTCHECKED

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_LICENSE "..\LICENSE"
!insertmacro MUI_PAGE_DIRECTORY
Page custom KeysPage KeysLeave
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Var Dlg
Var AField
Var OField
Var AKey
Var OKey

Function KeysPage
  !insertmacro MUI_HEADER_TEXT "Translation key" "Masis Dub translates with Claude or OpenAI. Paste one key, or skip and add it later."
  nsDialogs::Create 1018
  Pop $Dlg
  ${NSD_CreateLabel} 0 0 100% 12u "Anthropic (Claude) API key  —  console.anthropic.com/settings/keys"
  Pop $0
  ${NSD_CreatePassword} 0 14u 100% 13u ""
  Pop $AField
  ${NSD_CreateLabel} 0 38u 100% 12u "OpenAI API key  —  platform.openai.com/api-keys"
  Pop $0
  ${NSD_CreatePassword} 0 52u 100% 13u ""
  Pop $OField
  ${NSD_CreateLabel} 0 76u 100% 44u "Keys are saved for your Windows user as ANTHROPIC_API_KEY / OPENAI_API_KEY. Claude is used when both are set. Leave a field empty to keep what is already set. With no key, Masis Dub uses the Claude Code app (claude) if it is installed."
  Pop $0
  nsDialogs::Show
FunctionEnd

Function KeysLeave
  ${NSD_GetText} $AField $AKey
  ${NSD_GetText} $OField $OKey
FunctionEnd

Section "Masis Dub" SecMain
  SetOutPath "$INSTDIR\src"
  File "..\pyproject.toml"
  File "..\README.md"
  File "..\LICENSE"
  File "..\install.ps1"
  SetOutPath "$INSTDIR\src\masis_dub"
  File "..\masis_dub\*.py"
  SetOutPath "$INSTDIR"
  File "dub-video.cmd"

  ; API keys -> user environment (and this process, so nothing below needs a restart)
  ${If} $AKey != ""
    WriteRegStr HKCU "Environment" "ANTHROPIC_API_KEY" "$AKey"
    System::Call 'Kernel32::SetEnvironmentVariable(t "ANTHROPIC_API_KEY", t "$AKey")'
  ${EndIf}
  ${If} $OKey != ""
    WriteRegStr HKCU "Environment" "OPENAI_API_KEY" "$OKey"
    System::Call 'Kernel32::SetEnvironmentVariable(t "OPENAI_API_KEY", t "$OKey")'
  ${EndIf}

  DetailPrint "Installing Python, PyTorch and masis-dub. This downloads a few GB and takes a while..."
  System::Call 'Kernel32::SetEnvironmentVariable(t "MASIS_DUB_HOME", t "$INSTDIR")'
  System::Call 'Kernel32::SetEnvironmentVariable(t "MASIS_DUB_SRC", t "$INSTDIR\src")'
  nsExec::ExecToLog 'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$INSTDIR\src\install.ps1"'
  Pop $0
  ${If} $0 != 0
    MessageBox MB_ICONSTOP "Installing the Python packages failed (code $0). The log above shows why. Check your internet connection and run Setup again."
    Abort
  ${EndIf}
  IfFileExists "$INSTDIR\venv\Scripts\masis-dub.exe" +3
    MessageBox MB_ICONSTOP "masis-dub.exe was not created; the log above shows why."
    Abort

  CreateShortCut "$DESKTOP\Masis Dub.lnk" "$INSTDIR\dub-video.cmd" "" "$SYSDIR\imageres.dll" 18
  CreateShortCut "$SENDTO\Masis Dub.lnk" "$INSTDIR\dub-video.cmd" "" "$SYSDIR\imageres.dll" 18
  CreateDirectory "$SMPROGRAMS\Masis Dub"
  CreateShortCut "$SMPROGRAMS\Masis Dub\Masis Dub.lnk" "$INSTDIR\dub-video.cmd" "" "$SYSDIR\imageres.dll" 18
  CreateShortCut "$SMPROGRAMS\Masis Dub\Uninstall Masis Dub.lnk" "$INSTDIR\uninstall.exe"

  WriteUninstaller "$INSTDIR\uninstall.exe"
  !define UNKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\MasisDub"
  WriteRegStr HKCU "${UNKEY}" "DisplayName" "Masis Dub"
  WriteRegStr HKCU "${UNKEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNKEY}" "Publisher" "masis.ai"
  WriteRegStr HKCU "${UNKEY}" "UninstallString" '"$INSTDIR\uninstall.exe"'
  WriteRegStr HKCU "${UNKEY}" "InstallLocation" "$INSTDIR"
  WriteRegDWORD HKCU "${UNKEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNKEY}" "NoRepair" 1

  SendMessage ${HWND_BROADCAST} ${WM_SETTINGCHANGE} 0 "STR:Environment" /TIMEOUT=5000
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\Masis Dub.lnk"
  Delete "$SENDTO\Masis Dub.lnk"
  RMDir /r "$SMPROGRAMS\Masis Dub"
  Delete "$PROFILE\.local\bin\masis-dub.cmd"
  Delete "$PROFILE\.local\bin\masis-dub-web.cmd"
  DetailPrint "Removing the Python environment and downloaded models..."
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\MasisDub"
  ; API keys are left in place: other programs may use them
SectionEnd
