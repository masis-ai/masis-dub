import json, os, shutil, subprocess, sys, time

import numpy as np

T0 = time.time()


def log(*a):
    m, s = divmod(int(time.time() - T0), 60)
    print(f"[{m:02d}:{s:02d}]", *a, flush=True)


def setting(name, default=""):
    """MASIS_DUB_<name> from the environment; DUBBER_<name> (the tool's old name) still works."""
    return os.environ.get("MASIS_DUB_" + name) or os.environ.get("DUBBER_" + name) or default


def cpu_only():
    """MASIS_DUB_CPU=1 (or --cpu): run every model on the CPU, for GPUs too old or too small to use."""
    return setting("CPU").strip().lower() not in ("", "0", "false", "no")


def hide_gpus():
    """Make every library see no GPU. Must run before torch is imported to cover CUDA and ROCm."""
    os.environ["MASIS_DUB_CPU"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"


if cpu_only():
    hide_gpus()


def home():
    d = setting("HOME")
    if not d:
        d = os.path.join(os.path.expanduser("~"), ".masis-dub")
        old = os.path.join(os.path.expanduser("~"), ".dubber")  # installs from before the rename
        if not os.path.exists(d) and os.path.isdir(os.path.join(old, "models")):
            d = old
    os.makedirs(d, exist_ok=True)
    return d


# every downloaded model lives under ~/.masis-dub/models (one folder to delete), unless the user set HF_HOME
os.environ.setdefault("HF_HOME", os.path.join(home(), "models", "hf"))


def models_dir(*sub):
    d = os.path.join(home(), "models", *sub)
    os.makedirs(d, exist_ok=True)
    return d


_ff = None


def ffmpeg_bins():
    """(ffmpeg, ffprobe): the system's when installed, otherwise a static build fetched once."""
    global _ff
    if _ff:
        return _ff
    ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not (ff and fp):
        import static_ffmpeg
        static_ffmpeg.add_paths(weak=True)
        ff, fp = shutil.which("ffmpeg"), shutil.which("ffprobe")
    if not (ff and fp):
        sys.exit("ffmpeg was not found and could not be downloaded")
    _ff = (ff, fp)
    return _ff


def ffmpeg(*args):
    subprocess.run([ffmpeg_bins()[0], "-v", "error", "-y", *args], check=True)


def has_filter(name):
    out = subprocess.run([ffmpeg_bins()[0], "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    return any(l.split()[1:2] == [name] for l in out.splitlines() if len(l.split()) > 1)


def probe(src):
    out = subprocess.run([ffmpeg_bins()[1], "-v", "error", "-show_entries",
                          "stream=index,codec_type,codec_name,channels:stream_tags=language:format=duration",
                          "-of", "json", src], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def device():
    import torch
    if cpu_only():
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def free_gpu():
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def rms(x):
    return float(np.sqrt((np.asarray(x, np.float64) ** 2).mean()) + 1e-9)


def resample(x, sr, to):
    if sr == to:
        return np.asarray(x, np.float32)
    import torch, torchaudio
    return torchaudio.functional.resample(torch.tensor(np.asarray(x, np.float32)), sr, to).numpy()


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
