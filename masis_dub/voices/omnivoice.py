"""OmniVoice (k2-fsa): zero-shot cloning in 600+ languages. Code Apache-2.0; model weights CC BY-NC (non-commercial)."""
from ..util import log
from . import VoiceModel, as_mono, device

# Whisper codes OmniVoice spells differently (None = it doesn't know the language: read with no language)
LANG = {"ar": "arb", "jw": "jv", "ne": "npi", "mg": "plt", "tl": "fil", "fo": None, "la": None, "su": None, "und": None}


class OmniVoiceModel(VoiceModel):
    name = "omnivoice"
    requires = "omnivoice"
    timed = True

    def __init__(self, repo="k2-fsa/OmniVoice"):
        from omnivoice import OmniVoice
        dev, dt = device()
        log(f"loading OmniVoice on {dev}")
        self.m = OmniVoice.from_pretrained(repo, device_map=dev, dtype=dt)
        self.sr = self.m.sampling_rate

    def clone(self, ref_wav, ref_text):
        return self.m.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_text)

    def generate(self, text, voice, lang, duration=None):
        return as_mono(self.m.generate(text=text, voice_clone_prompt=voice, language=LANG.get(lang, lang),
                                       duration=duration)[0])
