"""Cut the words into lines, give every line a speaker, and pick a clean voice reference for every line.

With a script (fandom wiki page or "Name: line" text) the spoken words are matched to the script's words, so each
word gets the scripted speaker. Without one, lines are grouped by voice fingerprint (ECAPA) clustering.
"""
import difflib, html, json, os, re, urllib.parse, urllib.request

import numpy as np

from .util import free_gpu, log, models_dir

GAP = 0.7        # a pause this long starts a new line even with the same speaker
MAX_LINE = 12.0  # also keeps every reference clip under OmniVoice's 20 s limit
MIN_REF = 1.2    # shorter clips are too thin to clone a voice from


# ---------------- script ----------------

def fetch_wiki(url):
    u = urllib.parse.urlparse(url)
    page = urllib.parse.unquote(u.path.split("/wiki/", 1)[1])
    api = f"{u.scheme}://{u.netloc}/api.php?" + urllib.parse.urlencode(
        {"action": "parse", "page": page, "prop": "wikitext", "format": "json", "redirects": 1})
    req = urllib.request.Request(api, headers={"User-Agent": "masis-dub"})
    d = json.loads(urllib.request.urlopen(req, timeout=30).read())
    if "error" in d:
        raise SystemExit(f"wiki: {d['error'].get('info')}")
    return d["parse"]["wikitext"]["*"]


def plain(s):
    s = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", s)  # [[Bandit Heeler|Bandit]] -> Bandit
    s = re.sub(r"\{\{[^}]*\}\}", "", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"\[[^\]]*\]", " ", s)                        # [laughs]
    s = re.sub(r"<[^>]+>", " ", s)
    return html.unescape(s).strip()


NUM = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six", "7": "seven",
       "8": "eight", "9": "nine", "10": "ten"}


def norm(w):
    w = w.lower().replace("’", "'")
    w = re.sub(r"[^\w']", "", w).strip("'")
    return NUM.get(w, w)


def words_of(s):
    return [n for n in (norm(w) for w in re.split(r"[\s—–-]+", s)) if n]


def load_script(src):
    text = fetch_wiki(src) if src.startswith("http") else open(src, encoding="utf-8", errors="replace").read()
    out = []
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw or raw.startswith((":", "{", "[[File", "==", "|", "!")):
            continue
        m = re.match(r"^'''(.+?):?'''\s*:?\s*(.*)$", raw) or re.match(r"^([^\W\d][\w .,&'-]{0,40}):\s+(.*)$", raw)
        if not m:
            continue
        who, said = plain(m[1]).rstrip(":").strip(), plain(m[2])
        if not said or not who or (who.isupper() and len(who) > 12):
            continue
        who = re.sub(r"\s*(,|&| and )\s*", " + ", who)  # "Bluey, Bingo" -> "Bluey + Bingo"
        w = words_of(said)
        if w:
            out.append((who, w, said))
    if len(out) < 3:
        raise SystemExit("couldn't find 'Name: line' lines in the script")
    log(f"script: {len(out)} lines, {len({w for w, _, _ in out})} speakers")
    return out


def align(asr, script):
    sw, ss = [], []
    for who, ws, _ in script:
        sw += ws
        ss += [who] * len(ws)
    aw = [norm(w[2]) for w in asr]
    who, matched = [None] * len(asr), [False] * len(asr)
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, aw, sw, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(a1 - a0):
                who[a0 + k], matched[a0 + k] = ss[b0 + k], True
        elif op == "replace":  # misheard words: spread the script side's speakers over them
            for k in range(a1 - a0):
                who[a0 + k] = ss[b0 + min(b1 - b0 - 1, int(k * (b1 - b0) / (a1 - a0)))]
    for i in range(len(asr)):  # unscripted words take a close neighbour's speaker
        if who[i] is None:
            for j in (i - 1, i + 1):
                if 0 <= j < len(asr) and who[j] and matched[j] and abs(asr[j][0] - asr[i][0]) < 1.0:
                    who[i] = who[j]
                    break
    log(f"script matched {sum(matched)}/{len(asr)} spoken words")
    return who, matched


# ---------------- lines ----------------

def _cjk(ch):
    o = ord(ch)
    return 0x3000 <= o <= 0x9fff or 0xac00 <= o <= 0xd7af or 0xff00 <= o <= 0xffef


def join_words(words):
    """Join words with spaces, except between Japanese/Chinese/Korean characters, which whisper splits one by one."""
    out = ""
    for w in words:
        if out and not (_cjk(out[-1]) or _cjk(w[0])):
            out += " "
        out += w
    return out.strip()

def cut_lines(asr, who=None, matched=None):
    """asr = [(start, end, word, segment)]; who = speaker per word (script) or None."""
    lines, cur = [], None
    for i, (s, e, w, seg) in enumerate(asr):
        sp = who[i] if who else None
        new = cur is None or s - cur["end"] > GAP or e - cur["start"] > MAX_LINE
        if cur is not None and who is not None:
            new = new or (sp or "?") != cur["speaker"]
        elif cur is not None:
            new = new or seg != cur["seg"]  # no script: whisper's sentence breaks
        if new:
            if cur:
                lines.append(cur)
            cur = {"speaker": sp or "?", "start": s, "end": e, "words": [], "hit": 0, "seg": seg}
        cur["end"] = e
        cur["words"].append(w)
        cur["hit"] += bool(matched and matched[i])
    if cur:
        lines.append(cur)
    if who is not None:  # an ad-lib line takes the speaker of a scripted line right next to it
        for k, l in enumerate(lines):
            if l["hit"]:
                continue
            best = None
            for j in (k - 1, k + 1):
                if 0 <= j < len(lines) and lines[j]["hit"]:
                    gap = l["start"] - lines[j]["end"] if j < k else lines[j]["start"] - l["end"]
                    if gap < 0.8 and (best is None or gap < best[0]):
                        best = (gap, lines[j]["speaker"])
            l["speaker"] = best[1] if best else "?"
    out = []
    for k, l in enumerate(lines):
        prev_end = lines[k - 1]["end"] if k else 0
        nxt = lines[k + 1]["start"] if k + 1 < len(lines) else l["end"] + 1
        s = max(l["start"] - 0.12, (prev_end + l["start"]) / 2)
        e = min(l["end"] + 0.15, (l["end"] + nxt) / 2)
        if e - s >= 0.25:
            out.append({"id": len(out), "start": round(s, 3), "end": round(e, 3), "speaker": l["speaker"],
                        "text": join_words(l["words"])})
    return out


def spoken_span(voc, sr, s, e):
    """Trim a line to where its voice is (within 30 dB of its loudest 10 ms)."""
    x = voc[int(s * sr):int(e * sr)]
    h = int(0.01 * sr)
    n = len(x) // h
    if n < 3:
        return s, e
    d = 20 * np.log10(np.sqrt((x[:n * h].reshape(n, h).astype(np.float64) ** 2).mean(1)) + 1e-9)
    on = np.where(d > d.max() - 30)[0]
    return (s + on[0] * 0.01, s + (on[-1] + 1) * 0.01) if len(on) else (s, e)


# ---------------- voice fingerprints ----------------

class Fingerprint:
    def __init__(self, voc, sr):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        kw = {}
        try:
            from speechbrain.utils.fetching import LocalStrategy
            kw["local_strategy"] = LocalStrategy.COPY  # no symlinks (Windows)
        except Exception:
            pass
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.m = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                                savedir=models_dir("ecapa"), **kw)
        self.dev, self.torch = dev, torch
        from .util import resample
        self.y16 = resample(voc, sr, 16000)

    def __call__(self, a, b):
        return self._encode(self.y16[int(a * 16000):int(b * 16000)])

    def slower(self, a, b):
        """Second view for identity matching only. Never retime reference audio."""
        from scipy.signal import resample_poly
        return self._encode(resample_poly(self.y16[int(a * 16000):int(b * 16000)], 5, 4))

    def _encode(self, samples):
        x = self.torch.tensor(samples)
        if len(x) < 1600:
            return None
        with self.torch.no_grad():
            e = self.m.encode_batch(x[None].to(self.dev)).squeeze().cpu().numpy()
        return e / (np.linalg.norm(e) + 1e-9)

    def close(self):
        del self.m
        free_gpu()


def cluster(lines, fp, threshold=0.6, n_speakers=None):
    """Speakers by voice when there is no script. Lines >= 1 s are clustered; shorter ones join the closest voice."""
    from sklearn.cluster import AgglomerativeClustering
    idx = [i for i, l in enumerate(lines) if l["emb"] is not None and l["b"] - l["a"] >= 1.0]
    if len(idx) < 2:
        for l in lines:
            l["speaker"] = "Speaker 1"
        return
    if n_speakers is not None:
        n_speakers = max(1,min(n_speakers,len(idx)))
    X = np.stack([lines[i]["emb"] for i in idx])
    kw = {"n_clusters": n_speakers} if n_speakers else {"n_clusters": None, "distance_threshold": threshold}
    lab = AgglomerativeClustering(metric="cosine", linkage="average", **kw).fit_predict(X)
    cents = {}
    for c in set(lab):
        v = X[lab == c].mean(0)
        cents[c] = v / np.linalg.norm(v)
    talk = {c: sum(lines[i]["b"] - lines[i]["a"] for i, k in zip(idx, lab) if k == c) for c in cents}
    order = sorted(cents, key=lambda c: -talk[c])
    name = {c: f"Speaker {n + 1}" for n, c in enumerate(order)}
    lab_of = dict(zip(idx, lab))
    for i, l in enumerate(lines):
        if i in lab_of:
            l["speaker"] = name[lab_of[i]]
        elif l["emb"] is not None:
            l["speaker"] = name[max(cents, key=lambda c: float(l["emb"] @ cents[c]))]
        else:  # too short to fingerprint: same as the line before it
            l["speaker"] = lines[i - 1]["speaker"] if i else name[order[0]]
    log(f"found {len(cents)} voices: " + ", ".join(f"{name[c]} {talk[c]:.0f}s" for c in order))


def pick_references(lines, fp, min_sim=0.35):
    """Every line gets lines[i]['ref'] = index of the line whose original audio its new voice is cloned from:
    its own when long enough and clearly one person of the right voice, otherwise the closest clean line of the
    same speaker."""
    by = {}
    for l in lines:
        if l["emb"] is not None and l["b"] - l["a"] >= 1.5:
            by.setdefault(l["speaker"], []).append(l["emb"])
    cent = {}
    for sp, es in by.items():
        v = np.mean(es, 0)
        cent[sp] = v / np.linalg.norm(v)
    for l in lines:
        d = l["b"] - l["a"]
        l["ok"] = False
        if d < MIN_REF or l["emb"] is None or "+" in l["speaker"] or l["speaker"] == "?":
            continue
        sim = float(l["emb"] @ cent[l["speaker"]]) if l["speaker"] in cent else 1.0
        mixed = False
        if d >= 2.4:  # two people in one clip: its halves sound like different voices
            h1, h2 = fp(l["a"], (l["a"] + l["b"]) / 2), fp((l["a"] + l["b"]) / 2, l["b"])
            mixed = h1 is not None and h2 is not None and float(h1 @ h2) < 0.3
        l["sim"] = round(sim, 3)
        l["ok"] = sim >= min_sim and not mixed
    for i, l in enumerate(lines):
        if l["ok"] or "+" in l["speaker"]:  # several people at once: only their own clip has that
            l["ref"] = i
            continue
        c = [j for j, m in enumerate(lines) if m["ok"] and m["speaker"] == l["speaker"]]
        l["ref"] = min(c, key=lambda j: abs(lines[j]["a"] - l["a"])) if c else i
    own = sum(l["ref"] == i for i, l in enumerate(lines))
    log(f"voice references: {own} lines use their own clip, {len(lines) - own} borrow a cleaner one")
