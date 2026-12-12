# dubber installer for Windows (PowerShell):
#   powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/masis-ai/dubber/main/install.ps1 | iex"
# Installs into %USERPROFILE%\.dubber and adds a `dubber` command to %USERPROFILE%\.local\bin.
$ErrorActionPreference = "Stop"

$Repo = if ($env:DUBBER_REPO) { $env:DUBBER_REPO } else { "masis-ai/dubber" }
$Ref = if ($env:DUBBER_REF) { $env:DUBBER_REF } else { "main" }
$HomeDir = if ($env:DUBBER_HOME) { $env:DUBBER_HOME } else { Join-Path $env:USERPROFILE ".dubber" }
$BinDir = Join-Path $env:USERPROFILE ".local\bin"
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

Say "Downloading dubber ($Repo@$Ref)"
if ($env:DUBBER_SRC) {
    $Src = $env:DUBBER_SRC
} else {
    $Src = Join-Path $HomeDir "src"
    $zip = Join-Path $env:TEMP "dubber-src.zip"
    $tmp = Join-Path $env:TEMP "dubber-src"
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
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Say "NVIDIA GPU found: using PyTorch with CUDA 12.8"
    $TorchIndex = "https://download.pytorch.org/whl/cu128"
} else {
    Say "No NVIDIA GPU found: using CPU PyTorch (works, but slowly)"
    $TorchIndex = "https://download.pytorch.org/whl/cpu"
}

Say "Installing dubber (a few minutes)"
uv pip install --python $Py --quiet torch torchaudio --index-url $TorchIndex
Check "Installing PyTorch"
# keep exactly that build while the rest installs
$Pin = Join-Path $HomeDir "torch-pin.txt"
& $Py -c "import importlib.metadata as m; print('\n'.join(f'{p}=={m.version(p)}' for p in ('torch', 'torchaudio')))" | Set-Content -Encoding ASCII $Pin
uv pip install --python $Py --quiet -c $Pin --extra-index-url $TorchIndex --index-strategy unsafe-best-match $Src
Check "Installing dubber"

$shim = Join-Path $BinDir "dubber.cmd"
Set-Content -Path $shim -Value "@`"$Venv\Scripts\dubber.exe`" %*" -Encoding ASCII
Set-Content -Path (Join-Path $BinDir "dubber-web.cmd") -Value "@`"$Venv\Scripts\dubber-web.exe`" %*" -Encoding ASCII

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
  dubber my-video.mkv --lang es
  dubber my-video.mkv --lang hy --style "simple words for small kids" --start 30 --end 60

Models (~6 GB) download on first run into $HomeDir\models.
"@
