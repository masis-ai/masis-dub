#!/usr/bin/env sh
# masis-dub installer for macOS and Linux:
#   curl -LsSf https://raw.githubusercontent.com/masis-ai/masis-dub/main/install.sh | sh
# Installs into ~/.masis-dub (Python env + models) and puts `masis-dub` in ~/.local/bin.
set -eu

REPO="${MASIS_DUB_REPO:-${DUBBER_REPO:-masis-ai/masis-dub}}"
REF="${MASIS_DUB_REF:-${DUBBER_REF:-main}}"
HOME_DIR="${MASIS_DUB_HOME:-${DUBBER_HOME:-$HOME/.masis-dub}}"
BIN_DIR="$HOME/.local/bin"
# voice model: omnivoice (default, 600+ languages, non-commercial weights) or qwen3 (10 languages, Apache-2.0)
VOICE="${MASIS_DUB_VOICE_MODEL:-${DUBBER_VOICE_MODEL:-omnivoice}}"
case "$VOICE" in omnivoice) OTHER=qwen-tts ;; qwen3) OTHER=omnivoice ;; *) echo "MASIS_DUB_VOICE_MODEL must be omnivoice or qwen3"; exit 1 ;; esac

say() { printf '\033[1m%s\033[0m\n' "$*"; }

# installed before the rename (as "dubber" in ~/.dubber): move it over, keeping the downloaded models
if [ ! -e "$HOME_DIR" ] && [ -d "$HOME/.dubber/models" ] && [ -z "${MASIS_DUB_HOME:-}${DUBBER_HOME:-}" ]; then
  say "Moving ~/.dubber to $HOME_DIR"
  mv "$HOME/.dubber" "$HOME_DIR"
  rm -rf "$HOME_DIR/venv"   # its scripts point at the old folder; it is made again below
fi

mkdir -p "$HOME_DIR" "$BIN_DIR"

# uv: fast Python + package manager (installs its own Python, nothing system-wide)
if ! command -v uv >/dev/null 2>&1; then
  if [ -x "$HOME/.local/bin/uv" ]; then
    PATH="$HOME/.local/bin:$PATH"
  else
    say "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
    PATH="$HOME/.local/bin:$PATH"
  fi
fi

say "Downloading masis-dub ($REPO@$REF)"
if [ -n "${MASIS_DUB_SRC:-${DUBBER_SRC:-}}" ]; then
  SRC="${MASIS_DUB_SRC:-$DUBBER_SRC}"                     # install from a local checkout
else
  SRC="$HOME_DIR/src"
  rm -rf "$SRC.new" && mkdir -p "$SRC.new"
  curl -LsSf "https://github.com/$REPO/archive/$REF.tar.gz" | tar -xz -C "$SRC.new" --strip-components=1
  rm -rf "$SRC" && mv "$SRC.new" "$SRC"
fi

say "Creating the Python environment"
uv venv --quiet --allow-existing --python 3.11 "$HOME_DIR/venv"
PY="$HOME_DIR/venv/bin/python"

# PyTorch comes from its own index (CUDA build on NVIDIA machines, ROCm build on AMD ones); it is resolved together
# with everything else so no package can swap it for a mismatched build afterwards.
# MASIS_DUB_TORCH=cuda|rocm|cpu skips the detection.
TORCH_INDEX=""
TORCH_PKGS="torch torchaudio"
amd_gpu() {
  # the amdgpu driver's compute device, plus an AMD tool or an AMD display adapter
  [ -e /dev/kfd ] || return 1
  command -v rocminfo >/dev/null 2>&1 || command -v amd-smi >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1 && return 0
  command -v lspci >/dev/null 2>&1 && lspci 2>/dev/null | grep -Ei 'vga|display|3d' | grep -Eqi 'amd|ati'
}
case "$(uname -s)" in
  Linux)
    GPU="${MASIS_DUB_TORCH:-}"
    if [ -z "$GPU" ]; then
      if command -v nvidia-smi >/dev/null 2>&1; then GPU=cuda
      elif amd_gpu; then GPU=rocm
      else GPU=cpu; fi
    fi
    case "$GPU" in
      cuda)
        say "NVIDIA GPU: using PyTorch with CUDA 12.8"
        TORCH_INDEX="https://download.pytorch.org/whl/cu128" ;;
      rocm)
        say "AMD GPU: using PyTorch with ROCm 7.2"
        TORCH_INDEX="https://download.pytorch.org/whl/rocm7.2"
        # that index has newer torch builds than torchaudio ones, and torchaudio doesn't pin torch: keep them paired
        TORCH_PKGS="torch==2.11.0 torchaudio==2.11.0"
        if [ ! -r /dev/kfd ] || [ ! -w /dev/kfd ]; then
          echo "  Your user can't open /dev/kfd yet, so the GPU won't be used. Fix it with:"
          echo "    sudo usermod -aG render,video \$USER    (then log out and back in)"
        fi ;;
      cpu)
        if [ -n "${MASIS_DUB_TORCH:-}" ]; then say "Using CPU PyTorch (works, but slowly)"
        else say "No NVIDIA or AMD GPU found: using CPU PyTorch (works, but slowly)"; fi
        TORCH_INDEX="https://download.pytorch.org/whl/cpu" ;;
      *) echo "MASIS_DUB_TORCH must be cuda, rocm or cpu"; exit 1 ;;
    esac ;;
  Darwin)
    say "macOS: using PyTorch with the Apple GPU (MPS)" ;;
esac

say "Installing masis-dub with the $VOICE voice model (a few minutes)"
# the two voice models need different transformers versions: only one is installed at a time
uv pip uninstall --python "$PY" --quiet "$OTHER" 2>/dev/null || true
if [ -n "$TORCH_INDEX" ]; then
  uv pip install --python "$PY" --quiet $TORCH_PKGS --index-url "$TORCH_INDEX"
  # keep exactly that build while the rest installs
  "$PY" -c "import importlib.metadata as m; print('\n'.join(f'{p}=={m.version(p)}' for p in ('torch', 'torchaudio')))" \
    > "$HOME_DIR/torch-pin.txt"
  uv pip install --python "$PY" --quiet -c "$HOME_DIR/torch-pin.txt" --extra-index-url "$TORCH_INDEX" \
    --index-strategy unsafe-best-match "$SRC[$VOICE]"
else
  uv pip install --python "$PY" --quiet "$SRC[$VOICE]"
fi

ln -sf "$HOME_DIR/venv/bin/masis-dub" "$BIN_DIR/masis-dub"
ln -sf "$HOME_DIR/venv/bin/masis-dub-web" "$BIN_DIR/masis-dub-web"
# keep the old commands working for anyone who had them
for old in dubber dubber-web; do
  if [ -L "$BIN_DIR/$old" ]; then ln -sf "$HOME_DIR/venv/bin/$old" "$BIN_DIR/$old"; fi
done

say "Done."
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Add $BIN_DIR to your PATH, e.g.:  echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.profile" ;;
esac
cat <<EOF

Translation needs one of:
  export ANTHROPIC_API_KEY=sk-ant-...   (https://console.anthropic.com/settings/keys)
  export OPENAI_API_KEY=sk-...          (https://platform.openai.com/api-keys)
  or Claude Code (claude) installed and signed in
  or a local model server such as Ollama (ollama pull qwen2.5:7b): no key needed

Then:
  masis-dub my-video.mkv --lang es
  masis-dub my-video.mkv --lang hy --style "simple words for small kids" --start 30 --end 60

Models (~6 GB) download on first run into $HOME_DIR/models.
EOF
