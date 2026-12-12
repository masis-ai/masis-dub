"""Separation on a real episode, scored where we know nobody talks.

  real_bench.py DIR MANIFEST.json [candidate ...]

DIR/00/mix.wav = the episode's centre channel (as a stereo pair). MANIFEST = charclips manifest with script-aligned
lines (start/end). Score: level of the voices track in the pauses (>= 0.4 s away from any line) relative to its level
during lines. Lower = less music/effects left in the voices.
"""
import json, os, sys

import numpy as np

DIR, MAN = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], DIR] + sys.argv[3:]
import run_bench as rb  # noqa: E402

rb.V.update({
    "bandit+gate": ["@bandit", rb.gate],
    "ens_kim_bandit+gate": ["@ens_kim_bandit", rb.gate],
    "revive3e+gate": ["@bsr_revive3e", rb.gate],
    "bandit>kim": ["@bandit", rb.sep("vocals_mel_band_roformer.ckpt", "Vocals")],
    "kim>bandit": ["@kim", rb.bandit("speech")],
})


def main():
    lines = json.load(open(MAN))["lines"]
    want = sys.argv[2:] or ["kim", "bandit", "bsr_revive3e", "kim_ft2_bleedless", "becruily", "kim+mossformer",
                            "ens_kim_bandit", "kim>bandit", "bandit>kim", "kim+gate", "bandit+gate",
                            "ens_kim_bandit+gate"]
    clip = rb.CLIPS[0]
    sr = rb.SR
    mix = rb.rd(os.path.join(clip, "mix.wav"))
    talk = np.zeros(len(mix), bool)
    near = np.zeros(len(mix), bool)
    for l in lines:
        talk[int(l["start"] * sr):int(l["end"] * sr)] = True
        near[max(0, int((l["start"] - 0.4) * sr)):int((l["end"] + 0.4) * sr)] = True
    quiet = ~near
    out = {}
    for cand in want:
        print("==", cand, flush=True)
        rb.build(cand, rb.V)
        v = rb.fit(rb.rd(rb.path(cand, clip)), len(mix))
        e_t = float((v[talk] ** 2).mean())
        e_q = float((v[quiet] ** 2).mean())
        # loud moments in the pauses matter more than the average: 95th percentile of 50 ms frames
        h = int(0.05 * sr)
        q = v[quiet][: (quiet.sum() // h) * h].reshape(-1, h)
        p95 = float(np.percentile((q ** 2).mean(1), 95))
        out[cand] = {"pause_vs_speech_db": round(10 * np.log10(e_q / e_t), 1),
                     "pause_p95_vs_speech_db": round(10 * np.log10(p95 / e_t), 1)}
        print(cand, out[cand], flush=True)
    m_t, m_q = float((mix[talk] ** 2).mean()), float((mix[quiet] ** 2).mean())
    print(f"(the centre channel itself: pauses {10 * np.log10(m_q / m_t):.1f} dB vs speech)")
    for k, v in sorted(out.items(), key=lambda kv: kv[1]["pause_vs_speech_db"]):
        print(f"{k:24s} pauses {v['pause_vs_speech_db']:6.1f} dB   loud pauses {v['pause_p95_vs_speech_db']:6.1f} dB")
    json.dump(out, open(os.path.join(DIR, "real_scores.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
