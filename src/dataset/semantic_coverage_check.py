"""
Semantic Coverage Check Script

This script checks that object categories (semantic classes) in the evaluation dataset
also appear in the training dataset, ensuring the model has seen examples from each
category during training.

It is adapted from:
https://github.com/aminebdj/OpenYOLO3D

"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np

# ============================================================================
# Replica Dataset Configuration
# ============================================================================
DATASET_NAME = "replica"

CLASS_LABELS = [
    "basket", "bed", "bench", "bin", "blanket", "blinds", "book", "bottle",
    "box", "bowl", "camera", "cabinet", "candle", "chair", "clock", "cloth",
    "comforter", "cushion", "desk", "desk-organizer", "door", "indoor-plant",
    "lamp", "monitor", "nightstand", "panel", "picture", "pillar", "pillow",
    "pipe", "plant-stand", "plate", "pot", "sculpture", "shelf", "sofa",
    "stool", "switch", "table", "tablet", "tissue-paper", "tv-screen",
    "tv-stand", "vase", "vent", "wall-plug", "window", "rug"
]

VALID_CLASS_IDS = np.asarray([
    3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 26, 29,
    34, 35, 37, 44, 47, 52, 54, 56, 59, 60, 61, 62, 63, 64, 65, 70, 71,
    76, 78, 79, 80, 82, 83, 87, 88, 91, 92, 95, 97, 98
])

ID_TO_LABEL = {}
LABEL_TO_ID = {}
PRED_ID_TO_ID = {}

for pred_id, class_id in enumerate(VALID_CLASS_IDS):
    PRED_ID_TO_ID[pred_id] = class_id
    LABEL_TO_ID[CLASS_LABELS[pred_id]] = class_id
    ID_TO_LABEL[class_id] = CLASS_LABELS[pred_id]

# Classes to skip (background classes)
SKIPPED_CLASSES = ["undefined", "floor", "ceiling", "wall"]
SKIPPED_CLASS_IDS = {0, 1, 2, 4, 5, 6}  

# Scene splits
TRAIN_SCENES = ['office0', 'office1', 'office2', 'office3', 'room0', 'room1']
EVAL_SCENES = ['office4', 'room2']


def instance_id_to_semantic_id(instance_id: int) -> int:
    """
    Convert a Replica instance ID to semantic class ID.

    In Replica dataset, instance IDs are often encoded as:
    - semantic_class_id * 1000 + instance_number (for IDs >= 1000)
    - Or just the semantic class ID itself (for IDs < 1000)

    This function extracts the semantic class ID from an instance ID.
    """
    if instance_id < 0:
        return -1  # Invalid
    if instance_id >= 1000:
        return instance_id // 1000
    return instance_id


def get_semantic_label(semantic_id: int) -> str:
    """Get human-readable label for a semantic class ID."""
    if semantic_id in ID_TO_LABEL:
        return ID_TO_LABEL[semantic_id]
    return f"unknown_{semantic_id}"


def load_ground_truth_labels(gt_path: Path) -> np.ndarray:
    """Load ground truth instance labels from a text file."""
    return np.loadtxt(str(gt_path), dtype=np.int32)


def extract_semantic_classes_from_gt(gt_labels: np.ndarray) -> set:
    """Extract unique semantic class IDs from ground truth instance labels."""
    unique_instances = np.unique(gt_labels)
    semantic_ids = set()

    for inst_id in unique_instances:
        sem_id = instance_id_to_semantic_id(inst_id)
        if sem_id > 0 and sem_id not in SKIPPED_CLASS_IDS:
            semantic_ids.add(sem_id)

    return semantic_ids


def analyze_scene_from_gt(scene_name: str, data_root: Path) -> dict:
    """Analyze a single scene using ground truth labels."""
    gt_path = data_root / "ground_truth" / f"{scene_name}.txt"

    if not gt_path.exists():
        print(f"  Warning: Ground truth not found for {scene_name}")
        return {"scene": scene_name, "semantic_ids": set(), "instance_count": {}}

    labels = load_ground_truth_labels(gt_path)
    unique_instances = np.unique(labels)

    # Map to semantic classes
    semantic_ids = set()
    instance_per_class = defaultdict(set)

    for inst_id in unique_instances:
        if inst_id <= 0:
            continue
        sem_id = instance_id_to_semantic_id(inst_id)
        if sem_id > 0 and sem_id not in SKIPPED_CLASS_IDS:
            semantic_ids.add(sem_id)
            instance_per_class[sem_id].add(inst_id)

    return {
        "scene": scene_name,
        "semantic_ids": semantic_ids,
        "instance_count": {k: len(v) for k, v in instance_per_class.items()}
    }


def analyze_manifest(manifest_path: Path) -> tuple:
    """
    Analyze crops manifest to extract semantic classes per split.

    Returns:
        (train_data, eval_data) where each is a dict with semantic info
    """
    train_semantic_ids = set()
    eval_semantic_ids = set()
    train_instances = defaultdict(set)
    eval_instances = defaultdict(set)

    with open(manifest_path, 'r') as f:
        for line in f:
            record = json.loads(line.strip())
            inst_id = record.get("3d_instance_id", record.get("2d_mask_id", -1))
            split = record.get("split", "train")

            if inst_id <= 0:
                continue

            sem_id = instance_id_to_semantic_id(inst_id)
            if sem_id <= 0 or sem_id in SKIPPED_CLASS_IDS:
                continue

            if split == "train":
                train_semantic_ids.add(sem_id)
                train_instances[sem_id].add(inst_id)
            else:
                eval_semantic_ids.add(sem_id)
                eval_instances[sem_id].add(inst_id)

    return (
        {"semantic_ids": train_semantic_ids, "instance_count": {k: len(v) for k, v in train_instances.items()}},
        {"semantic_ids": eval_semantic_ids, "instance_count": {k: len(v) for k, v in eval_instances.items()}}
    )


def analyze_processed_metadata(processed_root: Path) -> tuple:
    """
    Analyze processed metadata.json files to extract semantic classes per split.

    Returns:
        (train_data, eval_data) where each is a dict with semantic info
    """
    train_semantic_ids = set()
    eval_semantic_ids = set()
    train_instances = defaultdict(set)
    eval_instances = defaultdict(set)

    for split in ["train", "eval"]:
        split_dir = processed_root / split
        if not split_dir.exists():
            continue

        for scene_dir in split_dir.iterdir():
            if not scene_dir.is_dir():
                continue

            metadata_path = scene_dir / "metadata.json"
            if not metadata_path.exists():
                continue

            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            for view in metadata.get("views", []):
                for mask_info in view.get("masks_in_view", []):
                    inst_id = mask_info.get("3d_instance_id", mask_info.get("2d_mask_id", -1))

                    if inst_id <= 0:
                        continue

                    sem_id = instance_id_to_semantic_id(inst_id)
                    if sem_id <= 0 or sem_id in SKIPPED_CLASS_IDS:
                        continue

                    if split == "train":
                        train_semantic_ids.add(sem_id)
                        train_instances[sem_id].add(inst_id)
                    else:
                        eval_semantic_ids.add(sem_id)
                        eval_instances[sem_id].add(inst_id)

    return (
        {"semantic_ids": train_semantic_ids, "instance_count": {k: len(v) for k, v in train_instances.items()}},
        {"semantic_ids": eval_semantic_ids, "instance_count": {k: len(v) for k, v in eval_instances.items()}}
    )


def print_coverage_report(train_data: dict, eval_data: dict, title: str = "Coverage Report"):
    """Print a detailed coverage report."""
    train_semantic = train_data["semantic_ids"]
    eval_semantic = eval_data["semantic_ids"]
    train_counts = train_data.get("instance_count", {})
    eval_counts = eval_data.get("instance_count", {})

    # Calculate coverage
    covered = eval_semantic & train_semantic
    missing = eval_semantic - train_semantic
    extra_in_train = train_semantic - eval_semantic

    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)

    print(f"\n📊 Summary Statistics:")
    print(f"   Training semantic classes: {len(train_semantic)}")
    print(f"   Evaluation semantic classes: {len(eval_semantic)}")
    print(f"   Covered in training: {len(covered)} / {len(eval_semantic)} ({100*len(covered)/max(len(eval_semantic),1):.1f}%)")

    if missing:
        print(f"\n❌ MISSING: {len(missing)} eval classes NOT in training:")
        for sem_id in sorted(missing):
            label = get_semantic_label(sem_id)
            count = eval_counts.get(sem_id, "?")
            print(f"      - Class {sem_id}: {label} ({count} instances in eval)")
    else:
        print(f"\n✅ All evaluation classes are covered in training!")

    print(f"\n✅ Covered Classes ({len(covered)}):")
    for sem_id in sorted(covered):
        label = get_semantic_label(sem_id)
        train_count = train_counts.get(sem_id, 0)
        eval_count = eval_counts.get(sem_id, 0)
        print(f"      - Class {sem_id}: {label:20s} (train: {train_count:3d}, eval: {eval_count:3d})")

    if extra_in_train:
        print(f"\nℹ️  Extra classes in training only ({len(extra_in_train)}):")
        for sem_id in sorted(extra_in_train):
            label = get_semantic_label(sem_id)
            count = train_counts.get(sem_id, "?")
            print(f"      - Class {sem_id}: {label} ({count} instances)")

    # Coverage summary
    print("\n" + "-" * 70)
    if not missing:
        print("✅ PASS: Complete semantic coverage - all eval classes seen in training")
    else:
        print(f"⚠️  WARNING: Incomplete coverage - {len(missing)} eval classes missing from training")
    print("-" * 70 + "\n")

    return len(missing) == 0


def generate_json_report(train_data: dict, eval_data: dict) -> dict:
    """Generate a JSON-serializable coverage report."""
    train_semantic = train_data["semantic_ids"]
    eval_semantic = eval_data["semantic_ids"]
    train_counts = train_data.get("instance_count", {})
    eval_counts = eval_data.get("instance_count", {})

    covered = eval_semantic & train_semantic
    missing = eval_semantic - train_semantic
    extra_in_train = train_semantic - eval_semantic

    return {
        "summary": {
            "train_classes": len(train_semantic),
            "eval_classes": len(eval_semantic),
            "covered_classes": len(covered),
            "missing_classes": len(missing),
            "coverage_percent": round(100 * len(covered) / max(len(eval_semantic), 1), 2)
        },
        "missing_in_training": [
            {
                "class_id": int(sem_id),
                "label": get_semantic_label(sem_id),
                "eval_instances": eval_counts.get(sem_id, 0)
            }
            for sem_id in sorted(missing)
        ],
        "covered": [
            {
                "class_id": int(sem_id),
                "label": get_semantic_label(sem_id),
                "train_instances": train_counts.get(sem_id, 0),
                "eval_instances": eval_counts.get(sem_id, 0)
            }
            for sem_id in sorted(covered)
        ],
        "extra_in_training": [
            {
                "class_id": int(sem_id),
                "label": get_semantic_label(sem_id),
                "train_instances": train_counts.get(sem_id, 0)
            }
            for sem_id in sorted(extra_in_train)
        ]
    }


def per_scene_analysis(data_root: Path, verbose: bool = False) -> dict:
    """Perform per-scene semantic class analysis."""
    results = {"train": {}, "eval": {}}

    for scene in TRAIN_SCENES:
        result = analyze_scene_from_gt(scene, data_root)
        results["train"][scene] = {
            "semantic_classes": [int(x) for x in sorted(list(result["semantic_ids"]))],
            "class_labels": {str(int(k)): get_semantic_label(k) for k in result["semantic_ids"]},
            "instance_counts": {str(int(k)): int(v) for k, v in result["instance_count"].items()}
        }

    for scene in EVAL_SCENES:
        result = analyze_scene_from_gt(scene, data_root)
        results["eval"][scene] = {
            "semantic_classes": [int(x) for x in sorted(list(result["semantic_ids"]))],
            "class_labels": {str(int(k)): get_semantic_label(k) for k in result["semantic_ids"]},
            "instance_counts": {str(int(k)): int(v) for k, v in result["instance_count"].items()}
        }

    return results


def main():
    parser = argparse.ArgumentParser(description="Check semantic coverage between train and eval datasets")
    parser.add_argument("--manifest", type=str, help="Path to manifest.jsonl file")
    parser.add_argument("--processed", type=str, help="Path to replica_processed directory")
    parser.add_argument("--raw", type=str, default="./data/replica",
                        help="Path to raw replica data directory")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--output-json", "-o", type=str, help="Output coverage report to JSON file")
    parser.add_argument("--per-scene", action="store_true", help="Include per-scene breakdown")
    args = parser.parse_args()

    data_root = Path(args.raw)
    all_pass = True

    # =========================================================================
    # Method 1: Check using manifest.jsonl (if provided or exists)
    # =========================================================================
    manifest_path = Path(args.manifest) if args.manifest else Path("./outputs/m2/manifest.jsonl")
    if manifest_path.exists():
        print(f"\n🔍 Analyzing manifest: {manifest_path}")
        train_data, eval_data = analyze_manifest(manifest_path)
        passed = print_coverage_report(train_data, eval_data, "Manifest-based Coverage (Generated Crops)")
        all_pass = all_pass and passed

    # =========================================================================
    # Method 2: Check using processed metadata.json files (if provided or exists)
    # =========================================================================
    processed_root = Path(args.processed) if args.processed else Path("./data/replica_processed")
    if processed_root.exists():
        print(f"\n🔍 Analyzing processed data: {processed_root}")
        train_data, eval_data = analyze_processed_metadata(processed_root)
        if train_data["semantic_ids"] or eval_data["semantic_ids"]:
            passed = print_coverage_report(train_data, eval_data, "Processed Metadata Coverage")
            all_pass = all_pass and passed

    # =========================================================================
    # Method 3: Check using raw ground truth files
    # =========================================================================
    gt_dir = data_root / "ground_truth"
    if gt_dir.exists():
        print(f"\n🔍 Analyzing raw ground truth: {gt_dir}")

        # Analyze training scenes
        train_semantic_ids = set()
        train_instance_counts = defaultdict(int)
        print("\n  Training scenes:")
        for scene in TRAIN_SCENES:
            result = analyze_scene_from_gt(scene, data_root)
            train_semantic_ids |= result["semantic_ids"]
            for sem_id, count in result["instance_count"].items():
                train_instance_counts[sem_id] += count
            if args.verbose:
                print(f"    {scene}: {len(result['semantic_ids'])} classes, "
                      f"{sum(result['instance_count'].values())} instances")

        # Analyze eval scenes
        eval_semantic_ids = set()
        eval_instance_counts = defaultdict(int)
        print("\n  Evaluation scenes:")
        for scene in EVAL_SCENES:
            result = analyze_scene_from_gt(scene, data_root)
            eval_semantic_ids |= result["semantic_ids"]
            for sem_id, count in result["instance_count"].items():
                eval_instance_counts[sem_id] += count
            if args.verbose:
                print(f"    {scene}: {len(result['semantic_ids'])} classes, "
                      f"{sum(result['instance_count'].values())} instances")

        train_data = {"semantic_ids": train_semantic_ids, "instance_count": dict(train_instance_counts)}
        eval_data = {"semantic_ids": eval_semantic_ids, "instance_count": dict(eval_instance_counts)}

        passed = print_coverage_report(train_data, eval_data, "Raw Ground Truth Coverage (Scene-level)")
        all_pass = all_pass and passed

    # Final summary
    print("\n" + "=" * 70)
    if all_pass:
        print("🎉 ALL COVERAGE CHECKS PASSED")
    else:
        print("⚠️  SOME COVERAGE CHECKS FAILED - Review missing classes above")
    print("=" * 70)

    # Generate JSON report if requested
    if args.output_json:
        json_report = {
            "dataset": DATASET_NAME,
            "train_scenes": TRAIN_SCENES,
            "eval_scenes": EVAL_SCENES,
        }

        # Add raw GT coverage if available
        if gt_dir.exists():
            json_report["raw_gt_coverage"] = generate_json_report(train_data, eval_data)

        # Add per-scene analysis if requested
        if args.per_scene and gt_dir.exists():
            json_report["per_scene"] = per_scene_analysis(data_root, args.verbose)

        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(json_report, f, indent=2)
        print(f"\n📄 Coverage report saved to: {output_path}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    exit(main())
