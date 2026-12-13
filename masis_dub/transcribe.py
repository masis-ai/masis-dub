"""Every spoken word with its time (faster-whisper over the clean voices track)."""
from .util import free_gpu, log, models_dir


def transcribe(y16, language=None, prompt=None, model=None):
    """-> ([(start, end, word)], language)"""
    from faster_whisper import WhisperModel
    import torch
    # faster-whisper's CUDA build needs NVIDIA; on AMD (ROCm PyTorch reports the GPU as "cuda" too) it runs on the CPU
    if torch.cuda.is_available() and not getattr(torch.version, "hip", None):
        tries = [("cuda", "float16"), ("cuda", "int8_float16"), ("cpu", "int8")]
        default = "large-v3"
    else:  # Mac / AMD / CPU: turbo is ~6x faster and its word times are as good
        tries = [("cpu", "int8")]
        default = "large-v3-turbo"
    name = model or default
    for dev, ct in tries:
        try:
            wm = WhisperModel(name, device=dev, compute_type=ct, cpu_threads=8, download_root=models_dir("whisper"))
            log(f"transcribing with whisper {name} on {dev}")
            segs, info = wm.transcribe(y16, language=language, word_timestamps=True, vad_filter=True, beam_size=5,
                                       condition_on_previous_text=False, initial_prompt=prompt)
            words = [(w.start, w.end, w.word.strip()) for s in segs for w in (s.words or []) if w.word.strip()]
            lang = info.language
            del wm
            free_gpu()
            return words, lang
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            log(f"whisper ran out of memory on {dev} {ct}, trying a smaller setting")
            free_gpu()
    raise RuntimeError("whisper could not run")
