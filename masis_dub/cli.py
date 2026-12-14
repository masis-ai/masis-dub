"""masis-dub VIDEO --lang hy   ->  VIDEO.hy.mkv/mp4 with the dubbed track first and the original second.

Steps (each saved in the work folder, so a rerun skips what's done):
  1 audio.wav          the source's audio track (the chosen range only)
  2 voices.wav / background.wav   separated dialogue / music+effects
  3 words.json         every spoken word with its time
  4 lines.json         lines, speakers, voice references
  5 translation.<lang>.json        {line id: translated text}; edit it and rerun to change lines
  6 dub.<lang>.wav     the new soundtrack, then the video
"""
import argparse, os, sys

import numpy as np
import soundfile as sf

from . import __version__
from .util import cpu_only, ffmpeg, hide_gpus, load_json, log, probe, resample, save_json

LANG_NAMES = {"hy": "Eastern Armenian", "en": "English", "es": "Spanish", "fr": "French", "de": "German",
              "it": "Italian", "pt": "Portuguese", "ru": "Russian", "uk": "Ukrainian", "tr": "Turkish",
              "ar": "Arabic", "fa": "Persian", "hi": "Hindi", "ja": "Japanese", "ko": "Korean", "zh": "Mandarin Chinese",
              "pl": "Polish", "nl": "Dutch", "sv": "Swedish", "el": "Greek", "he": "Hebrew", "ka": "Georgian",
              "id": "Indonesian", "vi": "Vietnamese", "th": "Thai"}


def parse():
    p = argparse.ArgumentParser(prog="masis-dub", description="Dub a video into another language, in the original voices.")
    p.add_argument("video")
    p.add_argument("--lang", required=True, help="target language code, e.g. hy, es, fr, ja")
    p.add_argument("--lang-name", help="how to call the language in the translation prompt (default from the code)")
    p.add_argument("--style", help='extra translation guidance, e.g. "simple words a 4 year old knows"')
    p.add_argument("--title", help="name of the show/film (helps the translation)")
    p.add_argument("--script", help="script with speaker names: fandom wiki URL or text file of 'Name: line'")
    p.add_argument("--source-lang", help="language spoken in the video (default: detect)")
    p.add_argument("--start", type=float, default=0.0, help="start of the part to dub, seconds")
    p.add_argument("--end", type=float, help="end of the part to dub, seconds")
    p.add_argument("--out", help="output video path")
    p.add_argument("--work", help="work folder (default: next to the output)")
    p.add_argument("--audio-track", type=int, help="ffprobe stream index of the audio track to use")
    p.add_argument("--cpu", action="store_true",
                   help="run everything on the CPU (slow; for GPUs that are too old or have under ~6 GB)")
    p.add_argument("--quick", action="store_true", help="separate a stereo mix in one pass, even for 5.1 (faster)")
    p.add_argument("--speakers", type=int, help="number of speakers when there is no script (default: detect)")
    p.add_argument("--diarizer", choices=["auto","ecapa","sortformer","community"], default="auto",
                   help="auto uses a cached Sortformer, otherwise ECAPA")
    p.add_argument("--diarizer-model", help="local Sortformer ONNX or approved Community-1 pipeline path")
    p.add_argument("--dialogue-context", action="store_true", help="ask the translation backend for speaker turn hints")
    p.add_argument("--face-model", help="optional OpenCV YuNet ONNX model for mouth motion")
    p.add_argument("--visual-source", help=argparse.SUPPRESS)
    p.add_argument("--speaker-threshold", type=float, default=0.6, help="voice clustering distance (higher = fewer speakers)")
    p.add_argument("--whisper-model", help="default large-v3 on NVIDIA, large-v3-turbo elsewhere")
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                   help="Claude effort for the translation")
    p.add_argument("--translator", default="auto", choices=["auto", "api", "openai", "claude-code", "local"],
                   help="auto: Claude API if ANTHROPIC_API_KEY is set, else OpenAI if OPENAI_API_KEY is set, "
                        "else the claude CLI (claude -p), else a local model server (Ollama, LM Studio, ...)")
    p.add_argument("--local-model", help="local model name, e.g. qwen2.5:7b (default: the server's first model)")
    p.add_argument("--local-url", help="OpenAI-compatible address of the local server (default http://localhost:11434/v1, Ollama)")
    p.add_argument("--voice-model", help="voice model that speaks the new lines: omnivoice (default, 600+ languages, "
                   "non-commercial weights), qwen3 (10 languages, Apache-2.0), or your own package.module:Class")
    p.add_argument("--translate-only", action="store_true", help="stop after the translation so you can edit it")
    p.add_argument("--redo", choices=["separate", "words", "lines", "translation"],
                   help="redo from this step even if it is saved")
    p.add_argument("--soundtrack-only", action="store_true", help=argparse.SUPPRESS)  # stop at work/dub.<lang>.flac
    p.add_argument("--version", action="version", version=f"masis-dub {__version__}")
    return p.parse_args()


def mux(src, info, st, dub, out, ranged, t0, t1, lang):
    """Video + the dub as the first (default) audio track + the original audio as the second."""
    log("writing the video")
    rng = ["-ss", str(t0), "-t", str(t1 - t0)] if ranged else []
    has_video = any(s.get("codec_type") == "video" for s in info["streams"])
    args = [*rng, "-i", src, "-i", dub]
    if has_video:
        args += ["-map", "0:v:0"]
    args += ["-map", "1:a", "-map", f"0:{st['index']}"]
    if has_video:
        args += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"] if ranged else ["-c:v", "copy"]
    args += ["-c:a:0", "aac", "-b:a:0", "192k", "-c:a:1", "aac" if ranged or out.endswith(".mp4") else "copy",
             "-metadata:s:a:0", f"title=Dub ({lang})", "-metadata:s:a:1", "title=Original",
             "-disposition:a:0", "default", "-disposition:a:1", "0", "-shortest"]
    if out.endswith(".mp4"):
        args += ["-movflags", "+faststart"]
    ffmpeg(*args, out)


def main():
    a = parse()
    if a.cpu or cpu_only():
        hide_gpus()   # before anything imports torch
        log("CPU only: the graphics card is not used")
    if a.local_url or a.local_model:
        from . import translate as tr_mod
        if a.local_url:
            tr_mod.LOCAL_URL = a.local_url.rstrip("/")
        if a.local_model:
            tr_mod.LOCAL_MODEL = a.local_model
        if a.translator == "auto":
            a.translator = "local"
    from . import voices
    vm = voices.model_class(a.voice_model)
    if not vm.supports(a.lang):
        sys.exit(f"the {vm.name} voice model can't speak {a.lang!r}; try --voice-model omnivoice")
    src = os.path.abspath(a.video)
    if not os.path.exists(src):
        sys.exit(f"no such file: {src}")
    info = probe(src)
    dur = float(info["format"].get("duration") or 0)
    t0, t1 = a.start, min(a.end or dur, dur) if dur else a.end
    ranged = t0 > 0 or (a.end is not None and t1 < dur - 0.05)
    stem, ext = os.path.splitext(os.path.basename(src))
    tag = f"{a.lang}" + (f".{int(t0)}-{int(t1)}" if ranged else "")
    out = os.path.abspath(a.out or os.path.join(os.path.dirname(src), f"{stem}.{tag}{'.mp4' if ranged else ext}"))
    work = os.path.abspath(a.work or os.path.join(os.path.dirname(out), f"{stem}.masis-dub" + (f".{int(t0)}-{int(t1)}" if ranged else "")))
    os.makedirs(work, exist_ok=True)
    W = lambda f: os.path.join(work, f)
    order = ["separate", "words", "lines", "translation"]
    redo = set(order[order.index(a.redo):]) if a.redo else set()
    log(f"masis-dub {__version__}: {os.path.basename(src)} -> {a.lang}, work folder {work}")

    from .separate import audio_stream
    st = audio_stream(src, a.audio_track)
    # 1-2: audio and separation
    from .separate import separate
    if "separate" in redo or not (os.path.exists(W("voices.wav")) and os.path.exists(W("background.wav"))):
        rng = ["-ss", str(t0), "-t", str(t1 - t0)] if ranged else []
        ffmpeg(*rng, "-i", src, "-map", f"0:{st['index']}", "-c:a", "pcm_f32le", W("audio.wav"))
        log("separating voices from music and effects")
        separate(W("audio.wav"), work, quick=a.quick)
        os.remove(W("audio.wav"))
        for f in ("words.json", "lines.json"):
            if os.path.exists(W(f)):
                os.remove(W(f))
    voc, vsr = sf.read(W("voices.wav"), dtype="float32")
    bg, bsr = sf.read(W("background.wav"), dtype="float32", always_2d=True)

    # 3: words
    script = None
    if a.script:
        from .speakers import load_script
        script = load_script(a.script)
    if "words" in redo or not os.path.exists(W("words.json")):
        from .transcribe import transcribe
        prompt = None
        if script:  # the script's words help whisper hear chaotic scenes
            prompt = " ".join(s for _, _, s in script)[-800:]
        words, src_lang = transcribe(resample(voc, vsr, 16000), a.source_lang, prompt, a.whisper_model)
        save_json(W("words.json"), {"language": src_lang, "words": words})
        if os.path.exists(W("lines.json")):
            os.remove(W("lines.json"))
    wj = load_json(W("words.json"))
    log(f"{len(wj['words'])} words in {wj['language']}")
    if not wj["words"]:
        sys.exit("no speech found")

    # 4: lines + speakers + references
    if "lines" in redo or not os.path.exists(W("lines.json")):
        from .speakers import Fingerprint, align, cut_lines, pick_references
        from .detection import detect, enrich, load_turns, segments
        from .turns import Turns
        fp = Fingerprint(voc, vsr)
        if script:
            asr = segments(wj["words"], Turns())
            who, matched = align(asr, script)
            lines = cut_lines(asr, who, matched)
            for l in lines:
                enrich(l, fp, voc, vsr)
            pick_references(lines, fp)
        else:
            from .translate import dialogue_hints
            from .visual import mouth_activity
            turns = load_turns(fp.y16, a.diarizer, a.diarizer_model)
            context = (lambda rows: dialogue_hints(rows, a.translator)) if a.dialogue_context else None
            visual = None
            if a.face_model and (a.visual_source or any(s.get("codec_type")=="video" for s in info["streams"])):
                visual = lambda rows: mouth_activity(a.visual_source or src, rows, a.face_model, t0)
            lines = detect(wj["words"], voc, vsr, fp, turns, a.speaker_threshold, a.speakers, context, visual)
            log(f"speaker review: {sum(l['review'] for l in lines)} of {len(lines)} lines")
        fp.close()
        if not lines:
            sys.exit("no usable dialogue found")
        for l in lines:
            l.pop("emb", None)
            l["a"], l["b"] = round(l["a"], 3), round(l["b"], 3)
        save_json(W("lines.json"), lines)
        tp = W(f"translation.{a.lang}.json")
        if os.path.exists(tp) and "translation" not in redo:
            log(f"lines changed: {tp} is from the old lines, moving it aside")
            os.replace(tp, tp + ".old")
    lines = load_json(W("lines.json"))
    log(f"{len(lines)} lines, speakers: " + ", ".join(sorted({l["speaker"] for l in lines})))

    # 5: translation
    tp = W(f"translation.{a.lang}.json")
    if "translation" in redo or not os.path.exists(tp):
        from .translate import translate
        tr = translate(lines, a.lang, a.lang_name or LANG_NAMES.get(a.lang), a.style, a.title, a.effort, a.translator)
        save_json(tp, {str(k): {"speaker": lines[k]["speaker"], "original": lines[k]["text"], "text": v}
                       for k, v in sorted(tr.items())})
        log(f"translation saved: {tp}")
    tr = load_json(tp)
    for l in lines:
        r = tr.get(str(l["id"]))
        l["say"] = (r["text"] if isinstance(r, dict) else r or "").strip()
    if a.translate_only:
        log(f"stopped after translating. Edit {tp} and run the same command again (without --translate-only).")
        return

    # 6: voices, mix, video
    from .synth import dub_lines
    track, rows = dub_lines(lines, voc, vsr, len(bg), bsr, a.lang, work, a.voice_model)
    with open(W(f"log.{a.lang}.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    mix = bg + track[:, None]
    pk = np.abs(mix).max()
    if pk > 0.98:
        mix *= 0.98 / pk
    if a.soundtrack_only:
        sf.write(W(f"dub.{a.lang}.flac"), mix, bsr, subtype="PCM_16")
        log(f"soundtrack written: {W(f'dub.{a.lang}.flac')}")
        return
    sf.write(W(f"dub.{a.lang}.wav"), mix, bsr, subtype="PCM_16")
    mux(src, info, st, W(f"dub.{a.lang}.wav"), out, ranged, t0, t1, a.lang)
    log(f"done: {out}")
    log(f"per-line log: {W(f'log.{a.lang}.txt')}; edit {tp} and rerun to change any line")


if __name__ == "__main__":
    main()
