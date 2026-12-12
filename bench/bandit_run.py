"""Bandit v2 (cinematic dialogue / music / effects separation) without its training harness.

  from bandit_run import BanditSep; b = BanditSep(repo, ckpt); stems = b(x, sr)  # -> {"speech": .., "music": .., "sfx": ..}

Weights: Zenodo 12701995 (CC BY-SA 4.0), Watcharasupat, Wu & Orife, "Remastering Divide and Remaster" (2024).
"""
import os, sys

import numpy as np
import torch

FS = 48000
KW = dict(in_channels=1, band_type="musical", n_bands=64, normalize_channel_independently=False,
          treat_channel_as_feature=True, n_sqm_modules=8, emb_dim=128, rnn_dim=256, bidirectional=True,
          rnn_type="GRU", mlp_dim=512, hidden_activation="Tanh", hidden_activation_kwargs=None, complex_mask=True,
          use_freq_weights=True, n_fft=2048, win_length=2048, hop_length=512, window_fn="hann_window", wkwargs=None,
          power=None, center=True, normalized=True, pad_mode="reflect", onesided=True, fs=FS)


class BanditSep:
    def __init__(self, repo, ckpt, device="cuda"):
        sys.path.insert(0, repo)
        if "pytorch_lightning" not in sys.modules:  # only used as an empty base class; skip the dependency
            import types
            sys.modules["pytorch_lightning"] = types.SimpleNamespace(LightningModule=torch.nn.Module)
        from src.models.bandit.bandit import Bandit
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}
        stems = sorted({k.split(".")[1] for k in sd if k.startswith("mask_estim.")})
        self.m = Bandit(stems=stems, **KW)
        missing, unexpected = self.m.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"bandit: missing weights {missing[:5]}")
        self.m.to(device).eval()
        self.dev, self.stems = device, stems

    @torch.inference_mode()
    def __call__(self, x, sr, chunk=8.0, hop=4.0):
        """x: mono float array at sr -> dict of stems at sr."""
        import torchaudio
        y = torch.tensor(np.asarray(x, np.float32))
        if sr != FS:
            y = torchaudio.functional.resample(y, sr, FS)
        n, C, H = len(y), int(chunk * FS), int(hop * FS)
        pad = C - H
        y = torch.nn.functional.pad(y, (pad, pad + C))
        win = torch.hann_window(C, periodic=True)
        out = {s: torch.zeros(len(y)) for s in self.stems}
        norm = torch.zeros(len(y))
        starts = list(range(0, len(y) - C + 1, H))
        for b in range(0, len(starts), 2):
            idx = starts[b:b + 2]
            seg = torch.stack([y[i:i + C] for i in idx])[:, None].to(self.dev)
            est = self.m({"mixture": {"audio": seg}}, mode="inference")["estimates"]
            for s in self.stems:
                a = est[s]["audio"][:, 0].float().cpu()
                for j, i in enumerate(idx):
                    out[s][i:i + C] += a[j] * win
            for i in idx:
                norm[i:i + C] += win
        res = {}
        for s in self.stems:
            z = (out[s] / norm.clamp_min(1e-3))[pad:pad + n]
            if sr != FS:
                z = torchaudio.functional.resample(z, FS, sr)
            res[s] = z.numpy()
        return res
