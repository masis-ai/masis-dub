"""Qwen3-TTS (Alibaba Qwen) Base model: voice cloning in 10 languages. Apache-2.0 code and weights."""
import os

from ..util import log, setting
from . import VoiceModel, as_mono, device

LANG = {"en": "English", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "de": "German", "fr": "French",
        "ru": "Russian", "pt": "Portuguese", "es": "Spanish", "it": "Italian"}


class Qwen3Model(VoiceModel):
    name = "qwen3"
    requires = "qwen_tts"

    def __init__(self):
        import torch
        from qwen_tts import Qwen3TTSModel
        dev, dt = device()
        if dev.startswith("cuda"):
            dt = torch.bfloat16
        repo = setting("QWEN3_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")
        log(f"loading {os.path.basename(repo)} on {dev}")
        self.m = Qwen3TTSModel.from_pretrained(repo, device_map=dev, dtype=dt, attn_implementation="sdpa")
        self.sr = 24000

    @classmethod
    def supports(cls, lang):
        return lang in LANG

    def clone(self, ref_wav, ref_text):
        return self.m.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_text)

    def generate(self, text, voice, lang, duration=None):
        wavs, self.sr = self.m.generate_voice_clone(text=text, language=LANG[lang], voice_clone_prompt=voice)
        return as_mono(wavs[0])
