"""Score voice/background separation methods on the make_set.py clips.

  run_bench.py SET [candidate ...]

Voice score: SI-SDR against the true voice (higher = better), and "gap bleed": how loud the estimate is where nobody
talks, relative to the speech (lower = less music/effects leaking into the pauses).
Background score: SI-SDR against the true background.
Results are cached in SET/res/<candidate>/NN.wav; scores go to SET/scores.json.
"""
import glob, json, os, sys

import numpy as np
import soundfile as sf

SR = 44100
SET = sys.argv[1]
CLIPS = sorted(glob.glob(os.path.join(SET, "[0-9][0-9]")))
RES = os.path.join(SET, "res")
MODELS = "/mnt/054b01e1-21d3-4ee1-8abb-238f175a1331/dubber-test/home/models/separation"


def rd(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        import torch, torchaudio
        x = torchaudio.functional.resample(torch.tensor(x), sr, SR).numpy()
    return x


def fit(x, n):
    return np.pad(x, (0, max(0, n - len(x))))[:n]


# ---------------- steps: each maps {clip: input wav path} -> {clip: output array} ----------------

_sep = {}


def sep(model, stem):
    def run(inputs, tag):
        from audio_separator.separator import Separator
        work = os.path.join(RES, "_work", tag)
        os.makedirs(work, exist_ok=True)
        if model not in _sep:
            _sep.clear()
            s = Separator(output_dir=work, model_file_dir=MODELS, log_level=40, output_format="WAV", sample_rate=SR)
            s.load_model(model)
            _sep[model] = s
        s = _sep[model]
        s.output_dir = work
        if hasattr(s, "model_instance") and s.model_instance:
            s.model_instance.output_dir = work
        out = {}
        for c, p in inputs.items():
            files = s.separate(p)
            files = [f if os.path.isabs(f) else os.path.join(work, f) for f in files]
            pick = [f for f in files if f"({stem.lower()})" in os.path.basename(f).lower()]
            if not pick:
                raise RuntimeError(f"{model}: no {stem} in {[os.path.basename(f) for f in files]}")
            out[c] = rd(pick[0])
            for f in files:
                os.remove(f)
        return out
    return run


_cv = {}


def mossformer(inputs, tag):
    from clearvoice import ClearVoice
    if "m" not in _cv:
        _cv["m"] = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])
    cv = _cv["m"]
    out = {}
    for c, p in inputs.items():
        y = np.asarray(cv(input_path=p, online_write=False)).reshape(-1).astype(np.float32)
        import torch, torchaudio
        out[c] = torchaudio.functional.resample(torch.tensor(y), 48000, SR).numpy()
    return out


_bd = {}
BANDIT_REPO = "/mnt/054b01e1-21d3-4ee1-8abb-238f175a1331/dubber-test/bandit-v2"
BANDIT_CKPT = "/mnt/054b01e1-21d3-4ee1-8abb-238f175a1331/dubber-test/home/models/bandit/checkpoint-multi.ckpt"


def bandit(*stems):
    def run(inputs, tag):
        from bandit_run import BanditSep
        if "m" not in _bd:
            _sep.clear()
            _bd["m"] = BanditSep(BANDIT_REPO, BANDIT_CKPT)
        out = {}
        for c, p in inputs.items():
            o = _bd["m"](rd(p), SR)
            out[c] = sum(o[s] for s in stems)
        return out
    return run


_vad = {}


def gate(inputs, tag):
    """Silence everything outside detected speech (Silero VAD), with short fades."""
    import torch, torchaudio
    from silero_vad import get_speech_timestamps, load_silero_vad
    if "m" not in _vad:
        _vad["m"] = load_silero_vad()
    out = {}
    for c, p in inputs.items():
        x = rd(p)
        x16 = torchaudio.functional.resample(torch.tensor(x), SR, 16000)
        ts = get_speech_timestamps(x16, _vad["m"], sampling_rate=16000, threshold=0.4, min_silence_duration_ms=150,
                                   speech_pad_ms=120)
        m = np.zeros(len(x), np.float32)
        for t in ts:
            m[int(t["start"] / 16000 * SR):int(t["end"] / 16000 * SR)] = 1
        k = int(0.03 * SR)
        m = np.convolve(m, np.ones(k) / k, "same")
        out[c] = x * m
    return out


# candidate = list of steps; "@name" means start from another candidate's output; "mix-@name" = mix minus it
V = {
    "kim": [sep("vocals_mel_band_roformer.ckpt", "Vocals")],
    "kim_ft3": [sep("mel_band_roformer_kim_ft3_unwa.ckpt", "Vocals")],
    "kim_ft2_bleedless": [sep("mel_band_roformer_kim_ft2_bleedless_unwa.ckpt", "Vocals")],
    "bsr_1297": [sep("model_bs_roformer_ep_317_sdr_12.9755.ckpt", "Vocals")],
    "becruily": [sep("mel_band_roformer_vocals_becruily.ckpt", "Vocals")],
    "gabox_v2": [sep("mel_band_roformer_vocals_v2_gabox.ckpt", "Vocals")],
    "bsr_revive3e": [sep("bs_roformer_vocals_revive_v3e_unwa.ckpt", "Vocals")],
    "mossformer": [mossformer],
    "kim+denoise": ["@kim", sep("denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt", "Dry")],
    "kim+debleed": ["@kim", sep("mel_band_roformer_denoise_debleed_gabox.ckpt", "Vocals")],
    "kim+mossformer": ["@kim", mossformer],
    "kim+gate": ["@kim", gate],
    "ens4": ["ens:kim,kim_ft3,bsr_1297,becruily"],
    "bandit": [bandit("speech")],
    "ens_kim_bandit": ["ens:kim,bandit"],
    "ens_kim_becruily_bandit": ["ens:kim,becruily,bandit"],
    "bandit+mossformer": ["@bandit", mossformer],
    "bandit+denoise": ["@bandit", sep("denoise_mel_band_roformer_aufr33_aggr_sdr_27.9768.ckpt", "Dry")],
}
BG = {
    "inst_bleedless_v3": [sep("mel_band_roformer_instrumental_bleedless_v3_gabox.ckpt", "Instrumental")],
    "inst_v8": [sep("mel_band_roformer_instrumental_instv8_gabox.ckpt", "Instrumental")],
    "bandit_music_sfx": [bandit("music", "sfx")],
    "ens_inst_bandit": ["ens:inst_bleedless_v3,bandit_music_sfx"],
}


def si_sdr(est, ref):
    a = (est @ ref) / (ref @ ref + 1e-12)
    t = a * ref
    return float(10 * np.log10((t @ t) / ((est - t) @ (est - t) + 1e-12) + 1e-12))


def gap_bleed(est, ref):
    h = int(0.02 * SR)
    n = len(ref) // h
    e_ref = (ref[:n * h].reshape(n, h) ** 2).mean(1)
    e_est = (est[:n * h].reshape(n, h) ** 2).mean(1)
    sil = e_ref < e_ref.max() * 1e-6
    talk = e_ref > e_ref.max() * 1e-3
    return float(10 * np.log10(e_est[sil].mean() / e_ref[talk].mean() + 1e-12)) if sil.any() else 0.0


def path(cand, c):
    return os.path.join(RES, cand, os.path.basename(c) + ".wav")


def build(cand, table):
    d = os.path.join(RES, cand)
    if all(os.path.exists(path(cand, c)) for c in CLIPS):
        return
    os.makedirs(d, exist_ok=True)
    steps = table[cand]
    first = steps[0]
    if isinstance(first, str) and first.startswith("ens:"):
        parts = first[4:].split(",")
        for p in parts:
            build(p, table)
        for c in CLIPS:
            sf.write(path(cand, c), np.mean([rd(path(p, c)) for p in parts], 0), SR, subtype="FLOAT")
        return
    if isinstance(first, str) and first.startswith("@"):
        build(first[1:], table)
        cur = {c: path(first[1:], c) for c in CLIPS}
        steps = steps[1:]
    else:
        cur = {c: os.path.join(c, "mix.wav") for c in CLIPS}
    for i, step in enumerate(steps):
        print(f"  {cand}: step {i + 1}/{len(steps)}", flush=True)
        res = step(cur, cand)
        tmp = {}
        for c, y in res.items():
            p = os.path.join(RES, "_work", f"{cand}-{i}-{os.path.basename(c)}.wav")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            sf.write(p, np.stack([y, y], 1), SR, subtype="FLOAT")
            tmp[c] = p
        cur = tmp
    for c in CLIPS:
        sf.write(path(cand, c), rd(cur[c]), SR, subtype="FLOAT")


def main():
    want = sys.argv[2:] or list(V) + list(BG)
    sp = os.path.join(SET, "scores.json")
    scores = json.load(open(sp)) if os.path.exists(sp) else {}
    for cand in want:
        table = V if cand in V else BG
        print("==", cand, flush=True)
        build(cand, table)
        r = {"si_sdr": [], "gap_bleed": []}
        for c in CLIPS:
            ref = rd(os.path.join(c, "voice.wav" if table is V else "bg.wav"))
            est = fit(rd(path(cand, c)), len(ref))
            r["si_sdr"].append(si_sdr(est, ref))
            if table is V:
                r["gap_bleed"].append(gap_bleed(est, ref))
        scores[cand] = {"kind": "voice" if table is V else "bg",
                        "si_sdr": round(float(np.mean(r["si_sdr"])), 2),
                        "si_sdr_by_level": [round(float(np.mean(r["si_sdr"][k::3])), 2) for k in range(3)],
                        "gap_bleed_db": round(float(np.mean(r["gap_bleed"])), 1) if r["gap_bleed"] else None}
        print(cand, scores[cand], flush=True)
        json.dump(scores, open(sp, "w"), indent=1)
    for k, v in sorted(scores.items(), key=lambda kv: (kv[1]["kind"], -kv[1]["si_sdr"])):
        print(f"{v['kind']:5s} {k:22s} SI-SDR {v['si_sdr']:6.2f}  by level {v['si_sdr_by_level']}  gap bleed {v['gap_bleed_db']}")


if __name__ == "__main__":
    main()
