"""Estimate recurring voices, then match dialogue turns to those voices."""

import numpy as np

# Distances use cosine units. A turn change is strong evidence, but audio
# can override a bad boundary when the alternatives are sufficiently poor.
CHANGE_PENALTY = 0.55
NEARBY_SECONDS = 12.0


def _unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-9)


def _groups(x, durations, threshold):
    """Cut the same tree twice. Preserve well-supported subgroups of similar voices."""
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(x) == 1:
        return [np.array([0])]
    tree = linkage(x, method="average", metric="cosine")
    fine = fcluster(tree, threshold, criterion="distance")
    # Relax the cut by about one third of the required similarity, so a
    # weak take can still land near the stronger takes of the same voice.
    broad = fcluster(tree, threshold + max(0, 1 - threshold) / 3, criterion="distance")
    groups = []
    for label in np.unique(broad):
        members = np.flatnonzero(broad == label)
        ids, sizes = np.unique(fine[members], return_counts=True)
        cores = [members[fine[members] == k] for k in ids[sizes >= 5]]
        if len(cores) >= 2:
            groups.extend(cores)
        else:
            groups.append(members)
    # Let short groups compete with established profiles before promoting
    # them. A distinct guest voice can still qualify in a single long take.
    groups.sort(key=lambda g: -durations[g].sum())
    stable, profiles = [], []
    for g in groups:
        center = _unit(x[g].mean(0))
        seconds = durations[g].sum()
        closest = max((center @ c for c in profiles), default=-1)
        if (
            not stable
            or len(g) >= 4
            or seconds >= 5
            or (seconds >= 2.5 and closest < 1 - threshold)
            or (seconds >= 1.5 and closest < 0.5 * (1 - threshold))
            or len(x) <= 4
        ):
            stable.append(g)
            profiles.append(center)
    return stable


def _decode(votes, changes):
    """Best path across turns, penalizing collisions at speaker changes.

    Only the best and runner-up predecessors matter at each change.
    """
    totals = votes[0].copy()
    states = np.arange(len(totals))
    parents = []
    for row, change in zip(votes[1:], changes[1:]):
        best = int(totals.argmax())
        prev = np.full(len(totals), best)
        if change:
            penalized = totals.copy()
            penalized[best] -= CHANGE_PENALTY
            prev[best] = penalized.argmax()
        totals = totals[prev] + row
        if change:
            totals[prev == states] -= CHANGE_PENALTY
        parents.append(prev)
    path = [int(totals.argmax())]
    for prev in reversed(parents):
        path.append(int(prev[path[-1]]))
    return path[::-1]


def _short_voices(features, duration, centers, threshold):
    """Admit a speaker with only brief replies if several match one another."""
    from scipy.cluster.hierarchy import fcluster, linkage

    replies = [v for i, v in features.items() if 0.5 <= duration[i] < 1 and np.max(centers @ v) < 0.2]
    if len(replies) < 4:
        return centers
    x = np.stack(replies)
    tree = linkage(x, method="average", metric="cosine")
    labels = fcluster(tree, threshold, criterion="distance")
    ids, sizes = np.unique(labels, return_counts=True)
    extra = [_unit(x[labels == k].mean(0)) for k in ids[sizes >= 4]]
    return np.vstack([centers, *extra]) if extra else centers


def _scores(lines, fp, threshold, duration):
    voiced = [i for i, l in enumerate(lines) if l["emb"] is not None and np.linalg.norm(l["emb"]) > 1e-9]
    idx = [i for i in voiced if duration[i] >= 1]
    if len(idx) < 2:
        # A clip of entirely short exchanges has no long enrollment samples.
        idx = voiced
    if not idx:
        return np.zeros((len(lines), 1))

    slower = getattr(fp, "slower", None)

    def view(i):
        l = lines[i]
        x = l["emb"]
        if slower is None:
            return x
        y = slower(l["a"], l["b"]) if duration[i] >= 0.6 else None
        return np.concatenate([x, y if y is not None else x]) / np.sqrt(2)

    features = {i: view(i) for i in voiced}
    x = np.stack([features[i] for i in idx])
    groups = _groups(x, duration[idx], threshold)
    centers = np.stack([_unit(x[g].mean(0)) for g in groups])
    if len(idx) < len(voiced):
        centers = _short_voices(features, duration, centers, threshold)
    scores = np.zeros((len(lines), len(centers)))
    for i, v in features.items():
        scores[i] = centers @ v
    # Give short reactions a small preference for voices established nearby.
    # Only confident lines vote, and the bonus never feeds back into itself.
    if len(centers) > 1:
        _nearby(scores, idx, duration, np.array([l["a"] for l in lines]))
    return scores


def _nearby(scores, idx, duration, starts):
    local = np.zeros_like(scores)
    for i in idx:
        a, b = np.partition(scores[i], -2)[-2:]
        if b < 0.35 or b - a < 0.08:
            continue
        k = int(scores[i].argmax())
        left, right = np.searchsorted(starts, [starts[i] - NEARBY_SECONDS, starts[i] + NEARBY_SECONDS])
        window = local[left:right, k]
        window[:] = np.maximum(window, 1 - abs(starts[left:right] - starts[i]) / NEARBY_SECONDS)
    scores += local * (1 - duration[:, None] / 1.5).clip(0, 1) * 0.25


def identify(lines, fp, threshold):
    """Set speaker IDs before confidence scoring. Keep the original embeddings for references."""
    if not lines:
        return
    duration = np.array([l["b"] - l["a"] for l in lines])
    scores = _scores(lines, fp, threshold, duration)
    # A confirmed turn shares an identity. Longer lines cast stronger votes.
    turns = []
    for i, l in enumerate(lines):
        if not turns or l.get("boundary") != "same":
            turns.append([])
        turns[-1].append(i)
    weights = duration.clip(0.1, 3)
    votes = np.array([np.average(scores[t], axis=0, weights=weights[t]) for t in turns])
    changes = [lines[t[0]].get("boundary") == "change" for t in turns]
    if scores.shape[1] == 1:
        # One acoustically indistinguishable pair can alternate repeatedly.
        # There is no evidence for a fresh identity at every boundary.
        path = [0]
        for change in changes[1:]:
            path.append(1 - path[-1] if change else 0)
    else:
        path = _decode(votes, changes)
    for t, row, label in zip(turns, votes, path):
        for i in t:
            lines[i]["speaker"] = label
            if label != row.argmax() or not np.any(row):
                lines[i]["conflict"] = True
