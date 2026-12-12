"""Say every translated line in the original speaker's voice (OmniVoice zero-shot cloning), timed to the original."""
import json, os, tempfile

import numpy as np
import soundfile as sf

from .util import ffmpeg, has_filter, log, resample, rms

MAX_SQUEEZE = 1.8  # never talk faster than this; a longer line runs on into the quiet after it instead
MIN_SPEED = 0.9   # never drawl slower than this to fill time
# Whisper codes OmniVoice spells differently (None = OmniVoice doesn't know the language: read with no language)
OMNI_LANG = {"ar": "arb", "jw": "jv", "ne": "npi", "mg": "plt", "tl": "fil", "fo": None, "la": None, "su": None, "und": None}


class Voice:
    def __init__(self, voc, sr, work):
        import torch
        from omnivoice import OmniVoice
        if torch.cuda.is_available():
            dev, dt = "cuda:0", torch.float16
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            dev, dt = "mps", torch.float32
        else:
            dev, dt = "cpu", torch.float32
        log(f"loading OmniVoice on {dev}")
        self.m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=dev, dtype=dt)
        self.sr = self.m.sampling_rate
        self.rubberband = has_filter("rubberband")
        self.bind(voc, sr, work)

    def bind(self, voc, sr, work):
        """Point the loaded model at another project's voices (the model itself stays loaded)."""
        self.voc, self.vsr, self.work = voc, sr, work
        self.prompts = {}

    def prompt(self, line):
        key = line["id"]
        if key not in self.prompts:
            x = self.voc[max(0, int((line["a"] - 0.05) * self.vsr)):int((line["b"] + 0.08) * self.vsr)]
            p = os.path.join(self.work, f"ref-{key:05d}.wav")
            sf.write(p, resample(x, self.vsr, 24000), 24000)
            self.prompts[key] = self.m.create_voice_clone_prompt(ref_audio=p, ref_text=line.get("reference_text",line["text"]))
        return self.prompts[key]

    def say(self, text, ref_line, lang, duration=None, seed=1):
        import torch
        torch.manual_seed(seed)
        y = self.m.generate(text=text, voice_clone_prompt=self.prompt(ref_line), language=OMNI_LANG.get(lang, lang),
                            duration=duration)[0]
        y = np.asarray(y, np.float32).reshape(-1)
        on = np.where(np.abs(y) > 0.01 * max(1e-6, np.abs(y).max()))[0]
        if len(on):
            y = y[max(0, on[0] - int(0.03 * self.sr)):on[-1] + int(0.06 * self.sr)]
        return y

    def stretch(self, y, factor):
        """Speed up (factor > 1) or slow down while keeping the pitch."""
        if abs(factor - 1) < 0.01:
            return y
        with tempfile.TemporaryDirectory() as t:
            a, b = os.path.join(t, "a.wav"), os.path.join(t, "b.wav")
            sf.write(a, y, self.sr)
            if self.rubberband:
                af = f"rubberband=tempo={factor:.5f}:transients=smooth:formant=preserved"
            else:
                af = f"atempo={factor:.5f}"
            ffmpeg("-i", a, "-af", af, b)
            return sf.read(b, dtype="float32")[0]


def voice_line(v, l, lines, voc, vsr, lang, out_sr, seed=1):
    """One line in its speaker's voice, fitted to the original line's time.
    -> (audio at out_sr, start sample, speed-up factor used)."""
    ref = lines[l["ref"]]
    target = max(0.25, l["b"] - l["a"])
    y = v.say(l["say"], ref, lang, seed=seed)
    nat = len(y) / v.sr
    nxt = next((m["a"] for m in lines[l["id"] + 1:] if m["a"] > l["a"]), l["b"] + 2)
    if nat / target > MAX_SQUEEZE:  # too much to say in the time: let it run into the pause after it
        target = max(target, min(nat / MAX_SQUEEZE, nxt - 0.05 - l["a"]))
    if abs(nat / target - 1) > 0.05:  # ask the model for the right length, within a natural pace
        want = float(np.clip(target, nat / 1.5, nat / 0.75))
        y = v.say(l["say"], ref, lang, duration=want, seed=seed)
    speed = (len(y) / v.sr) / target
    if speed < 1:  # a shorter line ends early instead of being drawn out (slow down 10% at most)
        speed = max(speed, MIN_SPEED)
    y = v.stretch(y, speed)
    y = resample(y, v.sr, out_sr)
    y *= rms(voc[int(l["a"] * vsr):int(l["b"] * vsr)]) / rms(y)
    return y.astype(np.float32), int(l["a"] * out_sr), speed


def unspoken(voc, vsr, lines, clips, n_out, out_sr, fade=0.06):
    """The original voices wherever no line is being dubbed: laughs, gasps, screams and other sounds without words.
    Faded out around every line (and its new audio) so none of the original speech is left under the dub."""
    if voc.ndim > 1:
        voc = voc.mean(axis=1)
    rate = 200  # mask points per second
    n = int(len(voc) / vsr * rate) + 2
    mask = np.ones(n, np.float32)
    for l in lines:
        c = (clips or {}).get(str(l["id"])) or {}
        end = l["b"]
        if c.get("take") and c.get("len"):
            end = max(end, c["p"] / out_sr + c["len"])
        a, b = int((l["a"] - fade) * rate), int((end + fade) * rate) + 1
        mask[max(0, a):max(0, b)] = 0
    k = max(1, int(fade * rate))
    mask = np.convolve(mask, np.ones(k, np.float32) / k, mode="same")
    mask = np.minimum(mask, np.convolve(mask, np.ones(k, np.float32) / k, mode="same"))  # stays 0 inside lines
    y = resample(voc, vsr, out_sr).astype(np.float32)
    g = np.interp(np.arange(len(y)) / out_sr * rate, np.arange(n), mask).astype(np.float32)
    y *= g
    out = np.zeros(n_out, np.float32)
    m = min(n_out, len(y))
    out[:m] = y[:m]
    return out


def clip_path(work, line_id, take):
    return os.path.join(work, "clips", f"{line_id:05d}-{take}.flac")


def place(track, y, p):
    q = min(len(track), p + len(y))
    if q > p:
        track[p:q] += y[:q - p]


def dub_lines(lines, voc, vsr, total_len, out_sr, lang, work):
    """-> mono dub track (total_len samples at out_sr) and a log row per line.
    Each line's audio is also kept in work/clips (take 1), listed in work/clips.json, so single lines can be redone."""
    v = Voice(voc, vsr, work)
    os.makedirs(os.path.join(work, "clips"), exist_ok=True)
    track = np.zeros(total_len, np.float32)
    rows, clips = [], {}
    todo = [l for l in lines if l.get("say")]
    for n, l in enumerate(todo):
        y, p, speed = voice_line(v, l, lines, voc, vsr, lang, out_sr)
        place(track, y, p)
        sf.write(clip_path(work, l["id"], 1), y, out_sr, subtype="PCM_24")
        clips[str(l["id"])] = {"p": p, "take": 1, "len": len(y) / out_sr, "takes": {"1": {"say": l["say"], "speed": round(speed, 3),
                                                                     "ref": l["ref"], "speaker": l["speaker"]}}}
        src = "own" if l["ref"] == l["id"] else "line %d" % l["ref"]
        rows.append(f"{l['a']:8.2f}  {l['speaker'][:14]:14s} {l['b'] - l['a']:5.2f}s x{speed:4.2f} "
                    f"ref {src:9s} | {l['text'][:50]} -> {l['say'][:60]}")
        if n % 10 == 0 or n == len(todo) - 1:
            log(f"voiced {n + 1}/{len(todo)} lines")
    with open(os.path.join(work, "clips.json"), "w") as f:
        json.dump({"sr": out_sr, "lang": lang, "lines": clips}, f)
    del v
    track += unspoken(voc, vsr, lines, clips, total_len, out_sr)
    return track, rows
