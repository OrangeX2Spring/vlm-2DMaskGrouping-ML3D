"""
Generate 8-Crop Grouping Samples for Milestone 4

Creates training/evaluation samples where each sample contains:
- 4 crops from object A (different views)
- 4 crops from object B (different views)
- Labels: binary string like "10110100" (anchored: first crop = always "1")

"""

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Any, Tuple

from src.dataset.splits import TRAIN_SCENES_SET, EVAL_SCENES_SET
from src.io.io_utils import load_jsonl

# Configuration
MIN_VIEWS_PER_OBJECT = 4  # Only use objects with >= 4 different views
CROPS_PER_OBJECT = 4      # 4 crops per object = 8 total per sample


def group_by_instance(rows: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """Group crops by 3D instance ID."""
    by_gid = defaultdict(list)
    for r in rows:
        by_gid[r["3d_instance_id"]].append(r)
    return dict(by_gid)


def filter_objects_with_enough_views(
    by_gid: Dict[int, List[Dict[str, Any]]],
    min_views: int = MIN_VIEWS_PER_OBJECT
) -> Dict[int, List[Dict[str, Any]]]:
    """Keep only objects that appear in >= min_views different views."""
    filtered = {}
    for gid, crops in by_gid.items():
        # Count unique views
        unique_views = set(c["view_id"] for c in crops)
        if len(unique_views) >= min_views:
            filtered[gid] = crops
    return filtered


def sample_diverse_views(
    crops: List[Dict[str, Any]],
    n: int,
    rng: random.Random
) -> List[Dict[str, Any]]:
    """
    Sample n crops from different views.

    Prioritizes view diversity - tries to get crops from n different views.
    """
    by_view = defaultdict(list)
    for c in crops:
        by_view[c["view_id"]].append(c)

    views = list(by_view.keys())

    if len(views) >= n:
        # Can get n different views - sample one crop from each of n views
        selected_views = rng.sample(views, n)
        return [rng.choice(by_view[v]) for v in selected_views]
    else:
        # Not enough views - get all views + sample additional from any view
        selected = []
        for v in views:
            selected.append(rng.choice(by_view[v]))

        remaining = n - len(selected)
        all_crops = [c for c in crops if c not in selected]
        if remaining > 0 and all_crops:
            selected.extend(rng.sample(all_crops, min(remaining, len(all_crops))))

        while len(selected) < n:
            selected.append(rng.choice(crops))

        return selected[:n]


def create_grouping_sample(
    crops_a: List[Dict[str, Any]],
    crops_b: List[Dict[str, Any]],
    gid_a: int,
    gid_b: int,
    rng: random.Random
) -> Dict[str, Any]:
    """
    Create a single 8-crop grouping sample.

    Returns dict with:
    - crops: list of 8 crop paths (shuffled)
    - labels: binary string like "10110100" (anchored: first = "1")
    - metadata
    """
    # Combine crops: A = 1, B = 0
    all_items = [(c, "1") for c in crops_a] + [(c, "0") for c in crops_b]

    rng.shuffle(all_items)
    crops = [item[0] for item in all_items]
    labels = [item[1] for item in all_items]

    # Anchor: ensure first crop is always "1"
    if labels[0] == "0":
        # Find index of a "1"
        idx_one = labels.index("1")
        # Swap crops and labels
        crops[0], crops[idx_one] = crops[idx_one], crops[0]
        labels[0], labels[idx_one] = labels[idx_one], labels[0]

    label_str = "".join(labels)

    return {
        "crops": [c["crop_path"] for c in crops],
        "labels": label_str,
        "gid_a": gid_a,  # Object that maps to "1"
        "gid_b": gid_b,  # Object that maps to "0"
        "scene_a": crops_a[0]["scene"],
        "scene_b": crops_b[0]["scene"],
        "view_ids_a": [c["view_id"] for c in crops_a],
        "view_ids_b": [c["view_id"] for c in crops_b],
    }


def generate_samples(
    by_gid: Dict[int, List[Dict[str, Any]]],
    max_samples_per_pair: int = 1,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Generate grouping samples from all valid object pairs.

    Args:
        by_gid: Objects grouped by instance ID (pre-filtered for min views)
        max_samples_per_pair: How many samples to generate per object pair
        seed: Random seed

    Returns:
        List of grouping samples
    """
    rng = random.Random(seed)
    gids = list(by_gid.keys())
    samples = []

    # Generate samples for all pairs of objects
    for i, gid_a in enumerate(gids):
        for gid_b in gids[i+1:]:
            for _ in range(max_samples_per_pair):
                # Sample 4 crops from each object (from different views)
                crops_a = sample_diverse_views(by_gid[gid_a], CROPS_PER_OBJECT, rng)
                crops_b = sample_diverse_views(by_gid[gid_b], CROPS_PER_OBJECT, rng)

                sample = create_grouping_sample(crops_a, crops_b, gid_a, gid_b, rng)
                samples.append(sample)

    rng.shuffle(samples)

    return samples


def write_samples(path: Path, samples: List[Dict[str, Any]]):
    """Write samples to JSONL file."""
    with open(path, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")


def print_statistics(
    by_gid: Dict[int, List[Dict[str, Any]]],
    samples: List[Dict[str, Any]],
    split_name: str
):
    """Print statistics about the generated samples."""
    print(f"\n{split_name} Statistics:")
    print(f"  Objects with >= {MIN_VIEWS_PER_OBJECT} views: {len(by_gid)}")
    print(f"  Total samples generated: {len(samples)}")

    if by_gid:
        views_per_obj = [len(set(c["view_id"] for c in crops)) for crops in by_gid.values()]
        print(f"  Views per object: min={min(views_per_obj)}, max={max(views_per_obj)}, avg={sum(views_per_obj)/len(views_per_obj):.1f}")

    if samples:
        # Check label distribution (should be 4 ones, 4 zeros per sample)
        ones_per_sample = [s["labels"].count("1") for s in samples]
        print(f"  Ones per sample (should be 4): {set(ones_per_sample)}")


def main():
    parser = argparse.ArgumentParser(description="Generate 8-crop grouping samples")
    parser.add_argument("--manifest", type=str, default="outputs/m2/manifest.jsonl",
                        help="Path to manifest.jsonl")
    parser.add_argument("--output-dir", type=str, default="outputs/m4",
                        help="Output directory")
    parser.add_argument("--max-samples-per-pair", type=int, default=1,
                        help="Max samples to generate per object pair")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="Limit training samples (for quick testing)")
    parser.add_argument("--max-eval-samples", type=int, default=None,
                        help="Limit eval samples (for quick testing)")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading manifest from {manifest_path}...")
    rows = load_jsonl(manifest_path)
    print(f"Loaded {len(rows)} total crops")

    # Split by scene
    train_rows = [r for r in rows if r["scene"] in TRAIN_SCENES_SET]
    eval_rows = [r for r in rows if r["scene"] in EVAL_SCENES_SET]

    print(f"\nTrain crops: {len(train_rows)} from scenes: {TRAIN_SCENES_SET}")
    print(f"Eval crops: {len(eval_rows)} from scenes: {EVAL_SCENES_SET}")

    # Process training data
    print("\n" + "="*50)
    print("Processing TRAINING data...")
    print("="*50)

    train_by_gid = group_by_instance(train_rows)
    print(f"Total objects in train: {len(train_by_gid)}")

    train_by_gid_filtered = filter_objects_with_enough_views(train_by_gid, MIN_VIEWS_PER_OBJECT)
    print(f"Objects with >= {MIN_VIEWS_PER_OBJECT} views: {len(train_by_gid_filtered)}")

    train_samples = generate_samples(
        train_by_gid_filtered,
        max_samples_per_pair=args.max_samples_per_pair,
        seed=args.seed
    )

    if args.max_train_samples and len(train_samples) > args.max_train_samples:
        train_samples = train_samples[:args.max_train_samples]
        print(f"Limited to {args.max_train_samples} training samples")

    print_statistics(train_by_gid_filtered, train_samples, "Training")

    # Process evaluation data
    print("\n" + "="*50)
    print("Processing EVALUATION data...")
    print("="*50)

    eval_by_gid = group_by_instance(eval_rows)
    print(f"Total objects in eval: {len(eval_by_gid)}")

    eval_by_gid_filtered = filter_objects_with_enough_views(eval_by_gid, MIN_VIEWS_PER_OBJECT)
    print(f"Objects with >= {MIN_VIEWS_PER_OBJECT} views: {len(eval_by_gid_filtered)}")

    eval_samples = generate_samples(
        eval_by_gid_filtered,
        max_samples_per_pair=args.max_samples_per_pair,
        seed=args.seed + 1 
    )

    if args.max_eval_samples and len(eval_samples) > args.max_eval_samples:
        eval_samples = eval_samples[:args.max_eval_samples]
        print(f"Limited to {args.max_eval_samples} eval samples")

    print_statistics(eval_by_gid_filtered, eval_samples, "Evaluation")

    write_samples(output_dir / "grouping_train.jsonl", train_samples)
    write_samples(output_dir / "grouping_eval.jsonl", eval_samples)

    train_objects_meta = {
        gid: {
            "gid": gid,
            "num_crops": len(crops),
            "num_views": len(set(c["view_id"] for c in crops)),
            "scenes": list(set(c["scene"] for c in crops)),
            "crop_paths": [c["crop_path"] for c in crops],
        }
        for gid, crops in train_by_gid_filtered.items()
    }

    eval_objects_meta = {
        gid: {
            "gid": gid,
            "num_crops": len(crops),
            "num_views": len(set(c["view_id"] for c in crops)),
            "scenes": list(set(c["scene"] for c in crops)),
            "crop_paths": [c["crop_path"] for c in crops],
        }
        for gid, crops in eval_by_gid_filtered.items()
    }

    with open(output_dir / "train_objects.json", "w") as f:
        json.dump(train_objects_meta, f, indent=2)

    with open(output_dir / "eval_objects.json", "w") as f:
        json.dump(eval_objects_meta, f, indent=2)

    print(f"\n" + "="*50)
    print("OUTPUT FILES:")
    print("="*50)
    print(f"  {output_dir / 'grouping_train.jsonl'}: {len(train_samples)} samples")
    print(f"  {output_dir / 'grouping_eval.jsonl'}: {len(eval_samples)} samples")
    print(f"  {output_dir / 'train_objects.json'}: {len(train_objects_meta)} objects")
    print(f"  {output_dir / 'eval_objects.json'}: {len(eval_objects_meta)} objects")
    print("\nDone!")


if __name__ == "__main__":
    main()
