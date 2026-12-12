"""Fuse local turn evidence and voice fingerprints without moving the recording."""

import os
import re

from .speakers import MAX_LINE, cluster, cut_lines, pick_references, spoken_span
from .turns import Turns
from .util import log, models_dir

TITLE = re.compile(r"(?:mr|mrs|ms|dr|prof|sr|sra|srta|mme|mlle)\.$", re.I)
REACTION = re.compile(r"(?:wow|huh|oh|ah|eh|hey|no|yes|yeah|ok|okay|hm+|uh|ay|hola|qué)[.!?…]*$", re.I)


def similarity(a, b):
    x, y = a["emb"], b["emb"]
    return float(x @ y) if x is not None and y is not None else None


def segments(words, turns):
    # A change next to punctuation often falls one word late. Keep the existing
    # boundary in that case rather than isolating the first word of a response.
    ends = [w.rstrip().endswith((".", "?", "!", "。", "？", "！")) for _, _, w in words]
    asr, seg, last = [], 0, -1.0
    for i, (s, e, w) in enumerate(words):
        if i and (ends[i - 1] or s - words[i - 1][1] > 0.7):
            seg += 1
            last = s
        elif i and s - last >= 0.55 and turns.change(words, i):
            seg += 1
            last = s
        asr.append((s, e, w, seg))
    return asr


def enrich(line, fp, voc, sr):
    line["a"], line["b"] = spoken_span(voc, sr, line["start"], line["end"])
    line["emb"] = fp(line["a"], line["b"])


def evidence(left, right, turns, hint):
    sim = similarity(left, right)
    vote = turns.compare(left["a"], left["b"], right["a"], right["b"])
    visible = left.get("mouth_track") is not None and left["mouth_track"] == right.get("mouth_track")
    if vote == -1 or hint == "change":
        return "change" if vote == -1 or (sim is not None and sim < 0.32) else "conflict"
    if vote == 1 and (visible or hint in ("same", "continue") or (sim is not None and sim >= 0.38)):
        return "same"
    if sim is not None and sim >= 0.32 and (visible or hint in ("same", "continue")):
        return "same"
    return "unknown"


def reconstruct(lines, turns, hints, fp, voc, sr):
    result = []
    for line in lines:
        if result:
            prev = result[-1]
            hint = hints.get(line["id"])
            gap = line["a"] - prev["b"]
            decision = evidence(prev, line, turns, hint)
            # Emotion can change the most recent fingerprint drastically. Recheck
            # against the preceding confirmed turn, but only for label continuity.
            if (
                decision == "unknown"
                and prev.get("boundary") == "same"
                and gap < 1.2
                and hint not in ("change", "carry")
                and turns.compare(prev["a"], prev["b"], line["a"], line["b"]) == 1
            ):
                anchor = result[-2]
                sim = similarity(anchor, line)
                if (
                    sim is not None
                    and sim >= 0.32
                    and turns.compare(anchor["a"], anchor["b"], line["a"], line["b"]) == 1
                ):
                    decision = "same"
                    hint = "same"
            # ASR sometimes attaches a long function word to a preceding scene.
            # Only shift its text if dialogue analysis and a long gap agree.
            parts = prev["text"].rsplit(None, 1)
            if (
                hint == "carry"
                and gap > 1.2
                and len(parts) == 2
                and re.fullmatch(r"(?:the|a|an|this|that|they're|we're|you|but|and|to)", parts[1], re.I)
            ):
                prev.setdefault("reference_text", prev["text"])
                line.setdefault("reference_text", line["text"])
                prev["text"] = parts[0]
                line["text"] = parts[1] + " " + line["text"]
                line["timing_review"] = prev["timing_review"] = True
                decision = "unknown"
            title = TITLE.search(prev["text"].split()[-1])
            fragment = hint == "continue" and not prev["text"].endswith(("!", "?", "。", "！", "？"))
            if (
                title
                and hint not in ("change", "carry")
                and turns.compare(prev["a"], prev["b"], line["a"], line["b"]) == 1
            ):
                decision = "same"
            if (
                decision == "same"
                and (fragment or title)
                and gap < 0.38
                and not REACTION.fullmatch(prev["text"])
                and not REACTION.fullmatch(line["text"])
                and line["end"] - prev["start"] <= MAX_LINE
                and not prev.get("timing_review")
                and not line.get("timing_review")
            ):
                prev["text"] += " " + line["text"]
                prev["end"] = line["end"]
                enrich(prev, fp, voc, sr)
                continue
            line["boundary"] = decision
        line["id"] = len(result)
        result.append(line)
    return result


def assign(lines, fp, threshold, count):
    cluster(lines, fp, threshold, count)
    raw = [l["speaker"] for l in lines]
    next_id = len(set(raw))
    # Only change local assignments when the streams agree. Never join two
    # text spans merely because their fingerprints happen to match.
    for i, l in enumerate(lines):
        l["confidence"] = "medium"
        if l["b"] - l["a"] < 1 or l["emb"] is None:
            l["confidence"] = "low"
        if not i:
            continue
        prev = lines[i - 1]
        state = l.get("boundary")
        if state == "same":
            if (
                l["b"] - l["a"] >= 1
                and prev["b"] - prev["a"] < 1
                and prev.get("boundary") not in ("same", "change", "conflict")
            ):
                prev["speaker"] = l["speaker"]
            else:
                l["speaker"] = prev["speaker"]
        elif state == "conflict" or (state == "change" and prev["speaker"] == l["speaker"]):
            l["confidence"] = "low"
            l["conflict"] = True
            if state == "change" and not count:
                next_id += 1
                l["speaker"] = f"Speaker {next_id}"
        elif state == "change" and raw[i] != raw[i - 1] and l["b"] - l["a"] >= 1:
            l["confidence"] = "high"
    # Stable, consecutive labels in order of first appearance.
    names = {}
    for l in lines:
        l["speaker"] = names.setdefault(l["speaker"], f"Speaker {len(names) + 1}")
    groups = {}
    for l in lines:
        if l["emb"] is not None and l["b"] - l["a"] >= 1 and not l.get("conflict"):
            groups.setdefault(l["speaker"], []).append(l)
    for sp, members in groups.items():
        groups[sp] = sorted(members, key=lambda m: m["b"] - m["a"], reverse=True)[:6]
    # Score against several exemplars, excluding the probe itself. A small
    # margin is a review signal, not a calibrated probability.
    for l in lines:
        if l["emb"] is None:
            continue
        scores = {}
        for sp, members in groups.items():
            sims = sorted((similarity(l, m) for m in members if m is not l), reverse=True)
            if sims:
                scores[sp] = sum(sims[:3]) / min(3, len(sims))
        own = scores.pop(l["speaker"], None)
        if own is not None:
            margin = own - max(scores.values(), default=0)
            l["speaker_margin"] = round(margin, 3)
            if margin < 0.06 or own < 0.19:
                l["confidence"] = "low"
            elif margin > 0.18 and own > 0.42 and not l.get("conflict"):
                l["confidence"] = "high"
        elif l["confidence"] != "low":
            l["confidence"] = "medium"


def detect(words, voc, sr, fp, turns, threshold=0.6, count=None, context=None, visual=None):
    lines = cut_lines(segments(words, turns))
    for l in lines:
        enrich(l, fp, voc, sr)
    if visual and lines:
        try:
            visual(lines)
        except Exception as exc:
            log("mouth tracking unavailable:", type(exc).__name__)
    hints = {}
    if context and lines:
        try:
            hints = context(lines)
        except (Exception, SystemExit) as exc:
            log("dialogue hints unavailable:", type(exc).__name__)
    lines = reconstruct(lines, turns, hints, fp, voc, sr)
    if not lines:
        return []
    assign(lines, fp, threshold, count)
    pick_references(lines, fp)
    for l in lines:
        if l["confidence"] == "low" and not l.get("conflict") and not l.get("timing_review"):
            # An immediate clean example from the same confirmed turn is safer than
            # cloning a fraction of a second in isolation.
            i = l["id"]
            for j in (i + 1, i - 1):
                if (
                    0 <= j < len(lines)
                    and lines[max(i, j)].get("boundary") == "same"
                    and lines[j]["ok"]
                    and lines[j]["speaker"] == l["speaker"]
                    and not lines[j].get("timing_review")
                ):
                    l["ref"] = j
                    l["confidence"] = "medium"
                    break
        if l["ref"] != l["id"] and (lines[l["ref"]].get("timing_review") or lines[l["ref"]].get("conflict")):
            l["confidence"] = "low"
        if l["confidence"] == "low" or l.get("timing_review"):
            # No borrowing another character's voice on a weak match.
            l["ref"] = l["id"]
        l["review"] = bool(
            l["confidence"] == "low" or l.get("timing_review") or not l["ok"] and l["ref"] == l["id"]
        )
        l["detected_speaker"] = l["speaker"]
    return lines


def load_turns(y16, backend, model):
    from .turns import sortformer, community

    if backend == "ecapa":
        return Turns()
    if backend == "community":
        return community(y16, model or "pyannote/speaker-diarization-community-1")
    path = model or os.path.join(models_dir("turns"), "sort.onnx")
    if backend == "auto" and not os.path.isfile(path):
        return Turns()
    try:
        return sortformer(y16, path)
    except Exception as exc:
        if backend != "auto":
            raise
        log("Sortformer unavailable, using ECAPA:", type(exc).__name__)
        return Turns()
