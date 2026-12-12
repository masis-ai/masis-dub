<p align="center"><img src="docs/banner.png" alt="dubber: auto-dub videos into 600+ languages" width="100%"></p>

<p align="center">
<a href="https://masis.ai/examples/"><b>Examples</b></a> ·
<a href="#install"><b>Install</b></a> ·
<a href="https://github.com/masis-ai/dubber/releases/latest"><b>Windows installer</b></a>
</p>

# dubber

Dub a video into another language, in the original actors' voices, on your own machine.

https://github.com/user-attachments/assets/3378464d-c934-4919-8f77-2ee16a7f549d

<sub>The Sarazanmai trailer in Japanese, then dubbed into English by dubber, in the same voices. Turn the sound on.
Sarazanmai PV © イクニラッパー／シリコマンダーズ, CC BY 3.0.</sub>

```
dubber episode.mkv --lang es
```

**[See examples →](https://masis.ai/examples/)** anime trailers dubbed from Japanese to English, and a scene
from *Night of the Living Dead* dubbed into Spanish and French. Switch between the original and the dub while it plays.

What it does:

1. **Separates** the soundtrack into dialogue and background (music + effects) with Mel-Band RoFormer models.
   On 5.1 sources the dialogue comes from the centre channel only, and the background from every channel.
2. **Transcribes** every word with its time (faster-whisper large-v3).
3. **Finds the speakers**: from a script if you give one (`--script`, a fandom wiki script page or a
   `Name: line` text file), otherwise by voice-fingerprint clustering (ECAPA).
4. **Translates** every line with Claude, sized to fit the time the original line takes.
5. **Re-voices** every line with [OmniVoice](https://github.com/k2-fsa/OmniVoice) zero-shot cloning. Each line is
   cloned from the line's own original audio. If that clip is too short, or has two people in it, the closest clean
   line from the same speaker is used instead. The new line is generated at the original line's length, then
   stretched to fit exactly, with the pitch kept the same, and matched to the original's loudness.
6. **Mixes** the new voices over the clean background and writes a video. The dub is the first audio track and the
   original audio is the second.

## Install

macOS:

```sh
curl -LsSf https://raw.githubusercontent.com/masis-ai/dubber/main/install.sh | sh
```

Linux: the same command. With an NVIDIA GPU (found through `nvidia-smi`) it installs PyTorch for CUDA 12.8,
otherwise the CPU build, which works but is much slower.

Windows: download **dubber-setup.exe** from the
[latest release](https://github.com/masis-ai/dubber/releases/latest) and run it. It asks for a translation key,
installs everything for your user (no admin), and puts a **Dubber** icon on the desktop: drag a video onto it, type the
language, done. (Windows SmartScreen may warn because the installer isn't signed: More info > Run anyway.)

Or, in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/masis-ai/dubber/main/install.ps1 | iex"
```

With pip, if you'd rather manage Python yourself (Python 3.10 to 3.12, any OS):

```sh
pip install git+https://github.com/masis-ai/dubber
```

That gives you the `dubber` and `dubber-web` commands. ffmpeg is used from your system if it's installed, otherwise
a static build is downloaded on the first run. On Linux with an NVIDIA GPU, install the CUDA build of PyTorch first
(`pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`) so pip doesn't pick another one.

With the installers, everything goes into `~/.dubber`: a Python environment made with [uv](https://docs.astral.sh/uv/), and the models
(about 6 GB), which download on the first run. To uninstall, delete `~/.dubber` and `~/.local/bin/dubber`.

Translation needs one of these (checked in this order):

- a Claude API key: `export ANTHROPIC_API_KEY=sk-ant-...` (https://console.anthropic.com/settings/keys)
- an OpenAI API key: `export OPENAI_API_KEY=sk-...` (https://platform.openai.com/api-keys)
- the [Claude Code](https://claude.com/claude-code) CLI (`claude -p`), installed and signed in
- a local model, no key and nothing leaves your machine: any OpenAI-compatible server such as
  [Ollama](https://ollama.com) (`ollama pull qwen2.5:7b`), LM Studio, llama.cpp's server or vLLM. Ollama is found by
  itself; for others pass `--local-url http://localhost:1234/v1` (or set `DUBBER_LOCAL_URL`). `--local-model` picks the
  model (default: the server's first one). Small models translate less naturally than Claude or GPT; a 7B model or
  larger is a good start.

`--translator api|openai|claude-code|local` picks one. `DUBBER_CLAUDE_MODEL` / `DUBBER_OPENAI_MODEL` change the model.

Transcription always runs locally (faster-whisper), whatever you pick for translation.

**Hardware:**
- An NVIDIA GPU with 8 GB or more is best: a 20-minute episode takes about 15–25 minutes.
- Apple Silicon Macs work. Separation and voices run on the GPU (MPS) and transcription on the CPU, so it is
  several times slower. Try `--quick` and a short range first.
- CPU-only machines work, but slowly.

## Use

```sh
# whole video
dubber episode.mkv --lang fr

# a 30-second test, with kid-friendly wording
dubber episode.mkv --lang hy --style "simple words a 4 year old knows" --start 30 --end 60

# speaker names from a script (also helps transcription in noisy scenes)
dubber episode.mkv --lang es --script "https://blueypedia.fandom.com/wiki/Hospital/Script"

# check the translation before voicing it
dubber episode.mkv --lang de --translate-only
#   ...edit episode.dubber/translation.de.json...
dubber episode.mkv --lang de
```

Every step is saved in the work folder (`<video>.dubber/`), so a rerun only redoes what changed:

| file | what |
|---|---|
| `voices.wav`, `background.wav` | separated dialogue and background (handy on their own for dubbing by hand) |
| `words.json` | every word with its time |
| `lines.json` | lines, speakers, and which clip each line's voice is cloned from |
| `translation.<lang>.json` | the translation; edit any line and rerun |
| `log.<lang>.txt` | one row per voiced line: timing, squeeze, reference |
| `dub.<lang>.wav` | the finished soundtrack |

`--redo separate|words|lines|translation` forces a step, and the steps after it, to run again.

Options: `dubber --help`.

## In your browser

```
dubber-web
```

opens a small page on this computer (http://127.0.0.1:8790): choose a video, pick the language, click **Dub video**,
and download the dubbed video when it's done. It runs the same `dubber` command on your machine; nothing is uploaded
anywhere. Uploads and results stay in `~/.dubber/web/` until you delete them.

## Limits

- Without a script, two speakers with very similar voices can end up as one speaker. Use `--speakers N`,
  `--speaker-threshold`, or a script.
- Lines where people talk over each other keep the first speaker's voice.
- Very short exclamations whose translation is much longer run a little past the original line, into the pause
  after it. Lines are never sped up more than 1.8×.

## Models and licences

dubber's own code is MIT-licensed. It downloads and runs these models, each under its own terms:

- [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (Apache-2.0): voice cloning and speech
- [Whisper large-v3 / turbo](https://huggingface.co/Systran) via faster-whisper (MIT): transcription
- [ECAPA speaker embeddings](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) (Apache-2.0)
- Mel-Band RoFormer separation models via [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)
- Claude (Anthropic API) or OpenAI: translation

Only dub videos you have the right to use. A cloned voice belongs to its owner.
