<p align="center"><img src="docs/banner.png" alt="masis-dub: auto-dub videos into 600+ languages" width="520"></p>

<p align="center">
<a href="#install"><b>Install</b></a> ·
<a href="https://github.com/masis-ai/masis-dub/releases/latest"><b>Windows installer</b></a> ·
<a href="https://masis.ai/examples/"><b>Examples</b></a>
</p>

# masis-dub

Dub a video into another language, in the original actors' voices, on your own machine.


https://github.com/user-attachments/assets/25a9b36e-d0cb-41ac-829c-a0e07999e67d


```
masis-dub episode.mkv --lang es
```

What it does:

1. **Separates** the soundtrack into dialogue and background (music + effects) with Mel-Band RoFormer models.
   On 5.1 sources the dialogue comes from the centre channel only, and the background from every channel.
2. **Transcribes** every word with its time (faster-whisper large-v3).
3. **Finds the speakers**: from a script if you give one (`--script`, a fandom wiki script page or a
   `Name: line` text file), otherwise by voice-fingerprint clustering (ECAPA).
4. **Translates** every line with Claude, OpenAI or a local model (Ollama, LM Studio), sized to fit the time the original line takes.
5. **Re-voices** every line with zero-shot voice cloning (the voice model is swappable, see
   [Voice models](#voice-models)). Each line is cloned from the line's own original audio. If that clip is too short, or has two people in it, the closest clean
   line from the same speaker is used instead. The new line is generated at the original line's length, then
   stretched to fit exactly, with the pitch kept the same, and matched to the original's loudness.
6. **Mixes** the new voices over the clean background and writes a video. The dub is the first audio track and the
   original audio is the second.

## Install

macOS:

```sh
curl -LsSf https://raw.githubusercontent.com/masis-ai/masis-dub/main/install.sh | sh
```

Linux: the same command. With an NVIDIA GPU (found through `nvidia-smi`) it installs PyTorch for CUDA 12.8, with an
AMD GPU (the amdgpu driver's `/dev/kfd`) PyTorch for ROCm 7.2, otherwise the CPU build, which works but is much slower.
Set `MASIS_DUB_TORCH=cuda`, `rocm` or `cpu` to choose yourself (on Windows, `cuda` or `cpu`).

Windows: download **masis-dub-setup.exe** from the
[latest release](https://github.com/masis-ai/masis-dub/releases/latest) and run it. It asks for a translation key,
installs everything for your user (no admin), and puts a **Masis Dub** icon on the desktop: drag a video onto it, type the
language, done. (Windows SmartScreen may warn because the installer isn't signed: More info > Run anyway.)

Or, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/masis-ai/masis-dub/main/install.ps1 | iex"
```

With pip, if you'd rather manage Python yourself (Python 3.10 to 3.12, any OS):

```sh
pip install "masis-dub[omnivoice] @ git+https://github.com/masis-ai/masis-dub"
```

That gives you the `masis-dub` and `masis-dub-web` commands, with the default voice model (`[qwen3]` instead
installs the other one, see [Voice models](#voice-models)). ffmpeg is used from your system if it's installed, otherwise
a static build is downloaded on the first run. On Linux with an NVIDIA GPU, install the CUDA build of PyTorch first
(`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`) so pip doesn't pick another one;
with an AMD GPU, the ROCm build (`--index-url https://download.pytorch.org/whl/rocm7.2`).

With the installers, everything goes into `~/.masis-dub`: a Python environment made with [uv](https://docs.astral.sh/uv/), and the models
(about 6 GB), which download on the first run. To uninstall, delete `~/.masis-dub` and `~/.local/bin/masis-dub`.

Translation needs one of these (checked in this order):

- a Claude API key: `export ANTHROPIC_API_KEY=sk-ant-...` (https://console.anthropic.com/settings/keys)
- an OpenAI API key: `export OPENAI_API_KEY=sk-...` (https://platform.openai.com/api-keys)
- the [Claude Code](https://claude.com/claude-code) CLI (`claude -p`), installed and signed in
- a local model, no key and nothing leaves your machine: any OpenAI-compatible server such as
  [Ollama](https://ollama.com) (`ollama pull qwen2.5:7b`), LM Studio, llama.cpp's server or vLLM. Ollama is found by
  itself; for others pass `--local-url http://localhost:1234/v1` (or set `MASIS_DUB_LOCAL_URL`). `--local-model` picks the
  model (default: the server's first one). Small models translate less naturally than Claude or GPT; a 7B model or
  larger is a good start.

`--translator api|openai|claude-code|local` picks one. `MASIS_DUB_CLAUDE_MODEL` / `MASIS_DUB_OPENAI_MODEL` change the model.

Transcription always runs locally (faster-whisper), whatever you pick for translation.

**Hardware:**
- An NVIDIA GPU with 8 GB or more is best: a 20-minute episode takes about 15–25 minutes.
- AMD GPUs on Linux work through ROCm (new, not yet tested by us: reports welcome). Separation and voices run on
  the GPU and transcription on the CPU. Your user needs access to the GPU (`sudo usermod -aG render,video $USER`, then
  log in again). Cards that ROCm doesn't list as supported may need `HSA_OVERRIDE_GFX_VERSION` set, for example
  `10.3.0` for RX 6000 cards or `11.0.0` for RX 7000 cards. AMD GPUs on Windows aren't supported yet.
- Apple Silicon Macs work. Separation and voices run on the GPU (MPS) and transcription on the CPU, so it is
  several times slower. Try `--quick` and a short range first.
- CPU-only machines work, but slowly.
- Older or small graphics cards (for example a GTX 650 with 2 GB or an RX 560 with 4 GB) can't run the models: add
  `--cpu` (or set `MASIS_DUB_CPU=1`, or tick **Use the CPU only** on the masis-dub-web page) to leave the card alone and
  run everything on the CPU.

## Use

```sh
# whole video
masis-dub episode.mkv --lang fr

# a 30-second test, with kid-friendly wording
masis-dub episode.mkv --lang hy --style "simple words a 4 year old knows" --start 30 --end 60

# speaker names from a script (also helps transcription in noisy scenes)
masis-dub episode.mkv --lang es --script "https://blueypedia.fandom.com/wiki/Hospital/Script"

# check the translation before voicing it
masis-dub episode.mkv --lang de --translate-only
#   ...edit episode.masis-dub/translation.de.json...
masis-dub episode.mkv --lang de
```

Every step is saved in the work folder (`<video>.masis-dub/`), so a rerun only redoes what changed:

| file | what |
|---|---|
| `voices.wav`, `background.wav` | separated dialogue and background (handy on their own for dubbing by hand) |
| `words.json` | every word with its time |
| `lines.json` | lines, speakers, and which clip each line's voice is cloned from |
| `translation.<lang>.json` | the translation; edit any line and rerun |
| `log.<lang>.txt` | one row per voiced line: timing, squeeze, reference |
| `dub.<lang>.wav` | the finished soundtrack |

`--redo separate|words|lines|translation` forces a step, and the steps after it, to run again.

Options: `masis-dub --help`.

## In your browser

```
masis-dub-web
```

opens a small page on this computer (http://127.0.0.1:8790): choose a video, pick the language, click **Dub video**,
and download the dubbed video when it's done. It runs the same `masis-dub` command on your machine; nothing is uploaded
anywhere. Uploads and results stay in `~/.masis-dub/web/` until you delete them.

## Voice models

The voice model is the part that speaks each translated line in the original speaker's voice. Pick one when you
install: the installers take `MASIS_DUB_VOICE_MODEL=qwen3`, pip takes `masis-dub[omnivoice]` or `masis-dub[qwen3]`.
Only one is installed at a time, because they need different versions of the same library.

| `--voice-model` | Languages | Model licence |
|---|---|---|
| `omnivoice` (default) | 600+ | CC BY-NC: **non-commercial use only** |
| `qwen3` | 10: en, zh, ja, ko, de, fr, ru, pt, es, it | Apache-2.0: commercial use allowed |

```
curl -LsSf https://raw.githubusercontent.com/masis-ai/masis-dub/main/install.sh | MASIS_DUB_VOICE_MODEL=qwen3 sh
```

Your own model works too: `--voice-model mypackage.module:MyVoice`, a class with `clone(ref_wav, ref_text)` and
`generate(text, voice, lang, duration=None)`. See [masis_dub/voices](masis_dub/voices/__init__.py).

## Limits

- Without a script, two speakers with very similar voices can end up as one speaker. Use `--speakers N`,
  `--speaker-threshold`, or a script.
- Lines where people talk over each other keep the first speaker's voice.
- Very short exclamations whose translation is much longer run a little past the original line, into the pause
  after it. Lines are never sped up more than 1.8×.

## Models and licences

masis-dub's own code is licensed under Apache-2.0. It downloads and runs these models, each under its own terms:

- Voice model, one of:
  - [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (code Apache-2.0; weights **CC BY-NC**, non-commercial only)
  - [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) (Apache-2.0)
- [Whisper large-v3 / turbo](https://huggingface.co/Systran) via faster-whisper (MIT): transcription
- [ECAPA speaker embeddings](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (Apache-2.0)
- Mel-Band RoFormer separation models via [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
- Claude (Anthropic API) or OpenAI: translation

Only dub videos you have the right to use. A cloned voice belongs to its owner.

For enterprise use, see [masis.ai/pricing](https://masis.ai/pricing/).
