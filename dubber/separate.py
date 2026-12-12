"""Split the soundtrack into voices (dialogue only) and background (music + effects, no voices).

5.1 sources: dialogue lives in the centre channel, so the voices come from the centre alone (adding the other
channels' "voices" mostly adds music). Every channel's background is separated on its own and folded down to stereo.
Stereo/mono sources (or --quick): one pass over a stereo mix.
"""
import os, shutil

import numpy as np
import soundfile as sf

from .util import ffmpeg, free_gpu, log, models_dir, probe

INST = os.environ.get("DUBBER_INST_MODEL", "mel_band_roformer_instrumental_bleedless_v3_gabox.ckpt")
VOC = os.environ.get("DUBBER_VOC_MODEL", "vocals_mel_band_roformer.ckpt")
SR = 44100
CH51 = ["FL", "FR", "FC", "LFE", "SL", "SR"]


def audio_stream(src, want=None):
    st = [s for s in probe(src)["streams"] if s.get("codec_type") == "audio"]
    if not st:
        raise SystemExit("the video has no audio track")
    if want is not None:
        return next(s for s in st if s["index"] == want)
    return max(st, key=lambda s: s.get("channels", 0))  # the surround track when there is one


class Sep:
    def __init__(self, work):
        from audio_separator.separator import Separator
        self.work = work
        self.Separator = Separator
        self.cache = {}

    def run(self, model, wav, stem):
        key = (model, stem)
        if key not in self.cache:
            self.cache.clear()  # one model in memory at a time
            free_gpu()
            s = self.Separator(output_dir=self.work, model_file_dir=models_dir("separation"), output_single_stem=stem,
                               log_level=30, output_format="WAV", sample_rate=SR)
            s.load_model(model)
            self.cache[key] = s
        s = self.cache[key]
        files = s.separate(wav)
        f = files[0] if os.path.isabs(files[0]) else os.path.join(self.work, files[0])
        x, _ = sf.read(f, dtype="float32", always_2d=True)
        os.remove(f)
        n = sf.info(wav).frames
        return np.pad(x, ((0, max(0, n - len(x))), (0, 0)))[:n]


def separate(src, out, quick=False, stream=None):
    """-> writes out/voices.wav (mono) and out/background.wav (stereo)."""
    work = os.path.join(out, "sep-work")
    os.makedirs(work, exist_ok=True)
    st = audio_stream(src, stream)
    chans = st.get("channels", 2)
    log(f"audio track {st['index']}: {chans} channels")
    sep = Sep(work)
    if chans >= 6 and not quick:
        # one wav per speaker channel (standard order FL FR FC LFE SL SR); the models want stereo, so each mono
        # channel goes in as a pair
        args = ["-i", src]
        for i, c in enumerate(CH51):
            args += ["-map", f"0:{st['index']}", "-af", f"pan=stereo|c0=c{i}|c1=c{i}", "-ar", str(SR),
                     os.path.join(work, f"in-{c}.wav")]
        ffmpeg(*args)
        bg = {}
        for c in CH51:
            w = os.path.join(work, f"in-{c}.wav")
            if c == "LFE":
                continue
            log(f"background from channel {c}")
            bg[c] = sep.run(INST, w, "Instrumental").mean(1)
        log("voices from the centre channel")
        voices = sep.run(VOC, os.path.join(work, "in-FC.wav"), "Vocals").mean(1)
        n = min(len(v) for v in bg.values())
        k = 0.7071  # ITU fold-down: centre and surrounds at -3 dB
        L = bg["FL"][:n] + k * bg["FC"][:n] + k * bg["SL"][:n]
        R = bg["FR"][:n] + k * bg["FC"][:n] + k * bg["SR"][:n]
        stereo = np.stack([L, R], 1)
        voices = voices[:n]
    else:
        wav = os.path.join(work, "in.wav")
        ffmpeg("-i", src, "-map", f"0:{st['index']}", "-ac", "2", "-ar", str(SR), wav)
        log("background")
        stereo = sep.run(INST, wav, "Instrumental")
        log("voices")
        voices = sep.run(VOC, wav, "Vocals").mean(1)
    sep.cache.clear()
    free_gpu()
    pk = np.abs(stereo).max()
    if pk > 0.99:
        stereo *= 0.99 / pk
    sf.write(os.path.join(out, "background.wav"), stereo, SR, subtype="PCM_24")
    sf.write(os.path.join(out, "voices.wav"), np.clip(voices, -1, 1), SR, subtype="PCM_24")
    shutil.rmtree(work, ignore_errors=True)
    return st
