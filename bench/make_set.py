"""Build a scored separation test: clean speech laid over real cartoon backgrounds, like dialogue in a scene.

  make_set.py OUT BG.wav [BG2.wav ...]

Writes OUT/NN/{mix.wav (stereo), voice.wav, bg.wav} at 44.1 kHz. Speech comes from Hi-Fi TTS readers and the
amitaro expressive corpus; lines are separated by pauses, and each clip has its own dialogue-to-background level.
"""
import glob, os, random, sys

import numpy as np
import soundfile as sf

SR = 44100
D = "/mnt/054b01e1-21d3-4ee1-8abb-238f175a1331/datasets"
LEN = 12.0
LEVELS = [9, 3, -3]  # dialogue over background, dB, measured while someone talks


def load(p):
    x, sr = sf.read(p, dtype="float32", always_2d=True)
    x = x.mean(1)
    if sr != SR:
        import torch, torchaudio
        x = torchaudio.functional.resample(torch.tensor(x), sr, SR).numpy()
    return x


def rms(x):
    return float(np.sqrt((x.astype(np.float64) ** 2).mean()) + 1e-12)


def main():
    out, bgs = sys.argv[1], sys.argv[2:]
    rnd = random.Random(7)
    hifi = sorted(glob.glob(f"{D}/natural-voices/hifi/wav/*/*.wav"))
    ami = sorted(glob.glob(f"{D}/voice-corpora/amitaro-ita/ITAcorpus_amitaro_2.2/44.1k/*/*.wav"))
    B = [load(b) for b in bgs]
    n = 0
    for k in range(18):
        pool = ami if k % 3 == 2 else hifi
        voice = np.zeros(int(LEN * SR), np.float32)
        t = rnd.uniform(0.3, 1.2)
        while t < LEN - 1.5:
            s = load(rnd.choice(pool))
            s = s[: int(min(len(s) / SR, LEN - t, 5.0) * SR)]
            voice[int(t * SR): int(t * SR) + len(s)] += s * rnd.uniform(0.7, 1.3)
            t += len(s) / SR + rnd.uniform(0.4, 1.6)
        bg = B[k % len(B)]
        # a background stretch with music/effects actually playing in it
        for _ in range(50):
            o = rnd.randint(0, len(bg) - len(voice) - 1)
            seg = bg[o:o + len(voice)].copy()
            if rms(seg) > 0.01:
                break
        talking = np.abs(voice) > 1e-4
        g = 10 ** (LEVELS[k % 3] / 20) * rms(seg) / rms(voice[talking])
        voice *= g
        mix = voice + seg
        pk = np.abs(mix).max()
        if pk > 0.95:
            voice, seg, mix = voice * 0.95 / pk, seg * 0.95 / pk, mix * 0.95 / pk
        d = os.path.join(out, f"{n:02d}")
        os.makedirs(d, exist_ok=True)
        sf.write(f"{d}/mix.wav", np.stack([mix, mix], 1), SR, subtype="FLOAT")
        sf.write(f"{d}/voice.wav", voice, SR, subtype="FLOAT")
        sf.write(f"{d}/bg.wav", seg, SR, subtype="FLOAT")
        n += 1
    print("clips", n)


if __name__ == "__main__":
    main()
