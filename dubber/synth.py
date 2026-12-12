"""Say every translated line in the original speaker's voice (OmniVoice zero-shot cloning), timed to the original."""
import os, tempfile

import numpy as np
import soundfile as sf

from .util import ffmpeg, has_filter, log, resample, rms

MAX_SQUEEZE = 1.8  # never talk faster than this; a longer line runs on into the quiet after it instead
# Whisper codes OmniVoice spells differently (None = OmniVoice doesn't know the language: read with no language)
OMNI_LANG = {"ar": "arb", "jw": "jv", "ne": "npi", "mg": "plt", "tl": "fil", "fo": None, "la": None, "su": None}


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
        self.voc, self.vsr, self.work = voc, sr, work
        self.prompts = {}
        self.rubberband = has_filter("rubberband")

    def prompt(self, line):
        key = line["id"]
        if key not in self.prompts:
            x = self.voc[max(0, int((line["a"] - 0.05) * self.vsr)):int((line["b"] + 0.08) * self.vsr)]
            p = os.path.join(self.work, f"ref-{key:05d}.wav")
            sf.write(p, resample(x, self.vsr, 24000), 24000)
            self.prompts[key] = self.m.create_voice_clone_prompt(ref_audio=p, ref_text=line["text"])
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


def dub_lines(lines, voc, vsr, total_len, out_sr, lang, work):
    """-> mono dub track (total_len samples at out_sr) and a log row per line."""
    v = Voice(voc, vsr, work)
    track = np.zeros(total_len, np.float32)
    rows = []
    todo = [l for l in lines if l.get("say")]
    for n, l in enumerate(todo):
        ref = lines[l["ref"]]
        target = max(0.25, l["b"] - l["a"])
        y = v.say(l["say"], ref, lang)
        nat = len(y) / v.sr
        nxt = next((m["a"] for m in lines[l["id"] + 1:] if m["a"] > l["a"]), l["b"] + 2)
        if nat / target > MAX_SQUEEZE:  # too much to say in the time: let it run into the pause after it
            target = max(target, min(nat / MAX_SQUEEZE, nxt - 0.05 - l["a"]))
        if abs(nat / target - 1) > 0.05:  # ask the model for the right length, within a natural pace
            want = float(np.clip(target, nat / 1.5, nat / 0.75))
            y = v.say(l["say"], ref, lang, duration=want)
        y = v.stretch(y, (len(y) / v.sr) / target)
        y = resample(y, v.sr, out_sr)
        y *= rms(voc[int(l["a"] * vsr):int(l["b"] * vsr)]) / rms(y)
        p = int(l["a"] * out_sr)
        q = min(total_len, p + len(y))
        if q > p:
            track[p:q] += y[:q - p]
        src = "own" if l["ref"] == l["id"] else "line %d" % l["ref"]
        rows.append(f"{l['a']:8.2f}  {l['speaker'][:14]:14s} {target:5.2f}s x{nat / target:4.2f} "
                    f"ref {src:9s} | {l['text'][:50]} -> {l['say'][:60]}")
        if n % 10 == 0 or n == len(todo) - 1:
            log(f"voiced {n + 1}/{len(todo)} lines")
    del v
    return track, rows
