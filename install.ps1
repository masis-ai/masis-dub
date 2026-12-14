# masis-dub installer for Windows (PowerShell):
#   powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/masis-ai/masis-dub/main/install.ps1 | iex"
# Installs into %USERPROFILE%\.masis-dub and adds a `masis-dub` command to %USERPROFILE%\.local\bin.
$ErrorActionPreference = "Stop"

function Setting($name, $default) {
    # MASIS_DUB_<name>; DUBBER_<name> (the tool's old name) still works
    $v = [Environment]::GetEnvironmentVariable("MASIS_DUB_$name")
    if (-not $v) { $v = [Environment]::GetEnvironmentVariable("DUBBER_$name") }
    if ($v) { $v } else { $default }
}
$Repo = Setting "REPO" "masis-ai/masis-dub"
$Ref = Setting "REF" "main"
$HomeDir = Setting "HOME" (Join-Path $env:USERPROFILE ".masis-dub")
$BinDir = Join-Path $env:USERPROFILE ".local\bin"
# voice model: omnivoice (default, 600+ languages, non-commercial weights) or qwen3 (10 languages, Apache-2.0)
$Voice = Setting "VOICE_MODEL" "omnivoice"
if ($Voice -eq "omnivoice") { $Other = "qwen-tts" } elseif ($Voice -eq "qwen3") { $Other = "omnivoice" } else { Write-Host "MASIS_DUB_VOICE_MODEL must be omnivoice or qwen3" -ForegroundColor Red; exit 1 }
# installed before the rename (as "dubber" in .dubber): move it over, keeping the downloaded models
$OldHome = Join-Path $env:USERPROFILE ".dubber"
if (-not (Test-Path $HomeDir) -and (Test-Path (Join-Path $OldHome "models"))) {
    Write-Host "Moving $OldHome to $HomeDir" -ForegroundColor Cyan
    Move-Item $OldHome $HomeDir
    $OldVenv = Join-Path $HomeDir "venv"
    if (Test-Path $OldVenv) { Remove-Item -Recurse -Force $OldVenv }
}
New-Item -ItemType Directory -Force -Path $HomeDir, $BinDir | Out-Null

function Say($m) { Write-Host $m -ForegroundColor Cyan }
function Check($what) { if ($LASTEXITCODE -ne 0) { Write-Host "$what failed (exit $LASTEXITCODE)" -ForegroundColor Red; exit 1 } }

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    $uvExe = Join-Path $BinDir "uv.exe"
    if (-not (Test-Path $uvExe)) {
        Say "Installing uv"
        $env:UV_NO_MODIFY_PATH = "1"
        powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
        Check "Installing uv"
    }
    $env:Path = "$BinDir;$env:Path"
}

Say "Downloading masis-dub ($Repo@$Ref)"
$SrcSetting = Setting "SRC" ""
if ($SrcSetting) {
    $Src = $SrcSetting
} else {
    $Src = Join-Path $HomeDir "src"
    $zip = Join-Path $env:TEMP "masis-dub-src.zip"
    $tmp = Join-Path $env:TEMP "masis-dub-src"
    Invoke-WebRequest -UseBasicParsing "https://github.com/$Repo/archive/$Ref.zip" -OutFile $zip
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    Expand-Archive $zip -DestinationPath $tmp
    if (Test-Path $Src) { Remove-Item -Recurse -Force $Src }
    Move-Item (Get-ChildItem $tmp | Select-Object -First 1).FullName $Src
    Remove-Item -Force $zip
}

Say "Creating the Python environment"
$Venv = Join-Path $HomeDir "venv"
uv venv --quiet --allow-existing --python 3.11 $Venv
Check "Creating the Python environment"
$Py = Join-Path $Venv "Scripts\python.exe"

# PyTorch comes from its own index, resolved together with everything else so nothing can swap it afterwards
# MASIS_DUB_TORCH=cuda|cpu skips the detection (cpu: a smaller download, for GPUs too old or too small to use)
$Torch = (Setting "TORCH" "").ToLower()
if ($Torch -and $Torch -ne "cuda" -and $Torch -ne "cpu") { Write-Host "MASIS_DUB_TORCH must be cuda or cpu" -ForegroundColor Red; exit 1 }
if ($Torch -eq "cpu") {
    Say "Using CPU PyTorch, as MASIS_DUB_TORCH asks (works, but slowly)"
    $TorchIndex = "https://download.pytorch.org/whl/cpu"
} elseif ($Torch -eq "cuda" -or (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Say "NVIDIA GPU found: using PyTorch with CUDA 12.8"
    $TorchIndex = "https://download.pytorch.org/whl/cu128"
} else {
    Say "No NVIDIA GPU found: using CPU PyTorch (works, but slowly)"
    $TorchIndex = "https://download.pytorch.org/whl/cpu"
}

Say "Installing masis-dub with the $Voice voice model (a few minutes)"
uv pip install --python $Py --quiet torch torchaudio --index-url $TorchIndex
Check "Installing PyTorch"
# keep exactly that build while the rest installs
$Pin = Join-Path $HomeDir "torch-pin.txt"
& $Py -c "import importlib.metadata as m; print('\n'.join(f'{p}=={m.version(p)}' for p in ('torch', 'torchaudio')))" | Set-Content -Encoding ASCII $Pin
# the two voice models need different transformers versions: only one is installed at a time
uv pip uninstall --python $Py --quiet $Other 2>$null
uv pip install --python $Py --quiet -c $Pin --extra-index-url $TorchIndex --index-strategy unsafe-best-match "${Src}[$Voice]"
Check "Installing masis-dub"

foreach ($cmd in "masis-dub", "masis-dub-web") {
    Set-Content -Path (Join-Path $BinDir "$cmd.cmd") -Value "@`"$Venv\Scripts\$cmd.exe`" %*" -Encoding ASCII
}
# keep the old commands working for anyone who had them
foreach ($cmd in "dubber", "dubber-web") {
    $old = Join-Path $BinDir "$cmd.cmd"
    if (Test-Path $old) { Set-Content -Path $old -Value "@`"$Venv\Scripts\$cmd.exe`" %*" -Encoding ASCII }
}

$userPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not ($userPath -split ";" | Where-Object { $_ -eq $BinDir })) {
    [Environment]::SetEnvironmentVariable("Path", "$BinDir;$userPath", "User")
    Say "Added $BinDir to your PATH (open a new terminal)."
}

Write-Host @"

Done. Translation needs one of these:
  setx ANTHROPIC_API_KEY sk-ant-...   (https://console.anthropic.com/settings/keys)
  setx OPENAI_API_KEY sk-...          (https://platform.openai.com/api-keys)
  or Claude Code (claude) installed and signed in
  or a local model server such as Ollama (ollama pull qwen2.5:7b): no key needed

Then, in a new terminal:
  masis-dub my-video.mkv --lang es
  masis-dub my-video.mkv --lang hy --style "simple words for small kids" --start 30 --end 60

Models (~6 GB) download on first run into $HomeDir\models.
"@
