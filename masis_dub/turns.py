"""Local speaker turns. A channel number only means something inside its window."""

import numpy as np


class Turns:
    def __init__(self, windows=()):
        self.windows = windows
        self.starts = [row[0] for row in windows]

    def label(self, a, b):
        # Use a shared window for both sides of an exchange, away from its edges.
        from bisect import bisect_right

        end = bisect_right(self.starts, a)
        candidates = [
            (min(a - t, t + len(p) * step - b), t, step, p)
            for t, step, p in self.windows[max(0, end - 2) : end]
            if t <= a and b <= t + len(p) * step + 0.08
        ]
        if not candidates:
            return None
        _, t, step, p = max(candidates, key=lambda x: x[0])

        def who(left, right):
            activity = p[max(0, round((left - t) / step)) : round((right - t) / step)]
            if not activity.size:
                return None
            mean = activity.mean(axis=0)
            top = int(mean.argmax())
            if mean[top] < 0.52 or mean.sum() - mean[top] > 0.25:
                return None
            return top

        return who

    def compare(self, a, b, c, d):
        who = self.label(a, d)
        if not who:
            return 0
        x, y = who(a, b), who(c, d)
        return 0 if x is None or y is None else (1 if x == y else -1)

    def change(self, words, i):
        # Demand sustained activity either side, never cut solely on silence.
        if not i:
            return False
        end, start = words[i - 1][1], words[i][0]
        return self.compare(max(0, end - 0.32), end, start, start + 0.32) == -1


def sortformer(y16, model):
    """Independent overlapping 24s windows. ECAPA supplies cross-window identity."""
    import librosa
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    net = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    filters = librosa.filters.mel(sr=16000, n_fft=512, n_mels=128)
    empty = np.empty((1, 0, 512), np.float32)
    zero = np.zeros(1, np.int64)
    windows = []
    for start in range(0, len(y16), 12 * 16000):
        x = y16[start : start + 24 * 16000]
        if len(x) < 1600:
            break
        x = np.r_[x[0], x[1:] - 0.97 * x[:-1]]
        stft = librosa.stft(x, n_fft=512, hop_length=160, win_length=400, window=np.hanning(400))
        mel = np.log(filters @ (np.abs(stft) ** 2) + 2**-24).T.astype(np.float32)
        pred = net.run(
            None,
            dict(
                chunk=mel[None],
                chunk_lengths=np.array([len(mel)], np.int64),
                spkcache=empty,
                spkcache_lengths=zero,
                fifo=empty,
                fifo_lengths=zero,
            ),
        )[0]
        windows.append((start / 16000, 0.08, pred[0]))
        if start + 24 * 16000 >= len(y16):
            break
    return Turns(windows)


def community(y16, path):
    import torch
    from pyannote.audio import Pipeline

    pipeline = Pipeline.from_pretrained(path)
    result = pipeline({"waveform": torch.from_numpy(y16)[None], "sample_rate": 16000})
    annotation = result.speaker_diarization
    labels = annotation.labels()
    windows = []
    for start in range(0, len(y16), 12 * 16000):
        t = start / 16000
        p = np.zeros((1200, len(labels)), np.float32)
        for turn, _, label in annotation.itertracks(yield_label=True):
            if turn.end > t and turn.start < t + 24:
                p[max(0, round((turn.start - t) * 50)) : round((turn.end - t) * 50), labels.index(label)] = 1
        windows.append((t, 0.02, p))
    return Turns(windows)
