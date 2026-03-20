import random
from collections import defaultdict

def group_by_instance(manifest_rows):
    by_gid = defaultdict(list)
    for r in manifest_rows:
        by_gid[r["3d_instance_id"]].append(r)
    return by_gid

def sample_positive_pairs(by_gid, max_pairs_per_gid=50):
    pairs = []
    for gid, items in by_gid.items():
        # require >=2 different views
        items_by_view = defaultdict(list)
        for it in items:
            items_by_view[it["view_id"]].append(it)
        views = list(items_by_view.keys())
        if len(views) < 2:
            continue

        # sample across different views
        for _ in range(min(max_pairs_per_gid, len(items))):
            a = random.choice(items)
            b = random.choice(items)
            if a["view_id"] == b["view_id"]:
                continue
            pairs.append((a, b, 1))
    return pairs

def sample_negative_pairs(manifest_rows, n_neg, rng=random):
    pairs = []
    while len(pairs) < n_neg:
        a = rng.choice(manifest_rows)
        b = rng.choice(manifest_rows)
        if a["3d_instance_id"] == b["3d_instance_id"]:
            continue
        pairs.append((a, b, 0))
    return pairs


def sample_overfit_pairs(
    manifest_rows,
    n_pos: int = 100,
    n_neg: int = 100,
    seed: int = 0,
):
    """Sample a small balanced set of pairs for overfitting."""
    rng = random.Random(seed)
    by_gid = defaultdict(list)
    for idx, row in enumerate(manifest_rows):
        by_gid[row["3d_instance_id"]].append(idx)

    # Build positives: same instance, different view
    pos_pairs = []
    pos_seen = set()
    candidates = [(gid, idxs) for gid, idxs in by_gid.items() if len(idxs) >= 2]
    max_trials = (n_pos + n_neg) * 50
    trials = 0
    while len(pos_pairs) < n_pos and trials < max_trials:
        trials += 1
        _, idxs = rng.choice(candidates)
        ia = rng.choice(idxs)
        ib = rng.choice(idxs)
        if manifest_rows[ia]["view_id"] == manifest_rows[ib]["view_id"]:
            continue
        key = (min(ia, ib), max(ia, ib))
        if key in pos_seen:
            continue
        pos_seen.add(key)
        pos_pairs.append((manifest_rows[ia], manifest_rows[ib], 1))

    if len(pos_pairs) < n_pos:
        raise ValueError(f"Could only sample {len(pos_pairs)} positive pairs (need {n_pos}).")

    # Build negatives: different instances
    neg_pairs = []
    neg_seen = set()
    gids = list(by_gid.keys())
    trials = 0
    while len(neg_pairs) < n_neg and trials < max_trials:
        trials += 1
        gid_a, gid_b = rng.sample(gids, 2)
        ia = rng.choice(by_gid[gid_a])
        ib = rng.choice(by_gid[gid_b])
        key = (min(ia, ib), max(ia, ib))
        if key in neg_seen:
            continue
        neg_seen.add(key)
        neg_pairs.append((manifest_rows[ia], manifest_rows[ib], 0))

    if len(neg_pairs) < n_neg:
        raise ValueError(f"Could only sample {len(neg_pairs)} negative pairs (need {n_neg}).")

    return pos_pairs + neg_pairs