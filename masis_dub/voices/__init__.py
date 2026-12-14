"""Voice models: the part that says a translated line in a speaker's voice, cloned from a short clip of them.

Pick one with --voice-model NAME (or MASIS_DUB_VOICE_MODEL):
  omnivoice   600+ languages (default). Model weights are CC BY-NC: non-commercial use only.
  qwen3       Qwen3-TTS: 10 languages (en zh ja ko de fr ru pt es it). Apache-2.0 weights.
Install the one you want as an extra: pip install "masis-dub[omnivoice]" or "masis-dub[qwen3]". They need different
transformers versions, so each gets its own environment (the installers take MASIS_DUB_VOICE_MODEL=qwen3).

Your own model: --voice-model mypackage.module:MyVoice, a class with the same methods as VoiceModel below.
"""
import importlib
import importlib.util

import numpy as np

from ..util import log, setting

BUILT_IN = {
    "omnivoice": "masis_dub.voices.omnivoice:OmniVoiceModel",
    "qwen3": "masis_dub.voices.qwen3:Qwen3Model",
}
DEFAULT = "omnivoice"


class VoiceModel:
    """What a voice model provides. Subclass it (or match these methods) to add your own."""
    name = "?"
    requires = None      # the Python module it needs, checked before any work
    sr = 24000           # sample rate of the audio generate() returns
    timed = False        # True if generate() can aim for a given length (duration=); otherwise the line is stretched

    @classmethod
    def supports(cls, lang):
        """Can it speak this language (an ISO code like "es")? Checked before any work, without loading the model."""
        return True

    def clone(self, ref_wav, ref_text):
        """A reusable voice prompt from a 24 kHz reference clip and what is said in it."""
        raise NotImplementedError

    def generate(self, text, voice, lang, duration=None):
        """Say text in that voice -> mono float32 audio at self.sr."""
        raise NotImplementedError


def device():
    import torch
    from ..util import cpu_only
    if cpu_only():
        return "cpu", torch.float32
    if torch.cuda.is_available():
        return "cuda:0", torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


def installed_default():
    """The default voice model if it is installed, else the first built-in one that is."""
    import importlib.util
    for name, pkg in ((DEFAULT, "omnivoice"), ("qwen3", "qwen_tts")):
        if importlib.util.find_spec(pkg):
            return name
    return DEFAULT


def model_class(name=None):
    """The class of a voice model, without loading it (so the language can be checked before any work)."""
    name = name or setting("VOICE_MODEL") or installed_default()
    target = BUILT_IN.get(name, name)
    if ":" not in target:
        raise SystemExit(f"Unknown voice model {name!r}. Built in: {', '.join(BUILT_IN)}; "
                         "or give your own as package.module:ClassName.")
    mod, cls = target.split(":", 1)
    extra = f' (pip install "masis-dub[{name}]", in its own environment)' if name in BUILT_IN else ""
    try:
        c = getattr(importlib.import_module(mod), cls)
    except ImportError as e:
        raise SystemExit(f"Voice model {name!r} isn't installed: {e}{extra}")
    need = getattr(c, "requires", None)
    if need and not importlib.util.find_spec(need):
        raise SystemExit(f"Voice model {name!r} isn't installed: no module {need!r}{extra}")
    return c


def load(name=None):
    m = model_class(name)()
    log(f"voice model: {m.name}")
    return m


def as_mono(y):
    return np.asarray(y, np.float32).reshape(-1)
