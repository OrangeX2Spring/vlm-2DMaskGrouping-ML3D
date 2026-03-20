import json
import sys
from pathlib import Path

# Project root (script lives in src/dataset/)
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent 
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.pairs import (
    group_by_instance,
    sample_positive_pairs,
    sample_negative_pairs,
    sample_overfit_pairs,
)
from src.dataset.splits import TRAIN_SCENES_SET, EVAL_SCENES_SET
from src.io.io_utils import load_jsonl


def write_pairs(path, pairs):
    with open(path, "w") as f:
        for a, b, y in pairs:
            f.write(json.dumps({
                "img1": a["crop_path"],
                "img2": b["crop_path"],
                "label": int(y),
                "scene": a["scene"],
                "gid1": a["3d_instance_id"],
                "gid2": b["3d_instance_id"],
            }) + "\n")


def main():
    repo = PROJECT_ROOT
    out_root = repo / "outputs" / "m2"
    manifest = out_root / "manifest.jsonl"
    rows = load_jsonl(manifest)

    # Scene-based split 
    train_rows = [r for r in rows if r["scene"] in TRAIN_SCENES_SET]
    eval_rows = [r for r in rows if r["scene"] in EVAL_SCENES_SET]

    print(f"Train rows: {len(train_rows)} from scenes: {TRAIN_SCENES_SET}")
    print(f"Eval rows: {len(eval_rows)} from scenes: {EVAL_SCENES_SET}")

    # Generate training pairs
    train_by_gid = group_by_instance(train_rows)
    pos = sample_positive_pairs(train_by_gid, max_pairs_per_gid=30)
    neg = sample_negative_pairs(train_rows, n_neg=2 * len(pos))  # 2x negatives

    write_pairs(out_root / "pairs_train.jsonl", pos + neg)
    print(f"Training pairs: {len(pos)} positive, {len(neg)} negative")

    # Generate eval pairs
    eval_by_gid = group_by_instance(eval_rows)
    pos_e = sample_positive_pairs(eval_by_gid, max_pairs_per_gid=20)
    neg_e = sample_negative_pairs(eval_rows, n_neg=2 * len(pos_e))
    write_pairs(out_root / "pairs_eval.jsonl", pos_e + neg_e)
    print(f"Eval pairs: {len(pos_e)} positive, {len(neg_e)} negative")

    # Generate small balanced overfit set (100 pos / 100 neg)
    overfit_pairs = sample_overfit_pairs(train_rows, n_pos=100, n_neg=100, seed=0)
    write_pairs(out_root / "pairs_train_overfit.jsonl", overfit_pairs)
    print("Overfit pairs: 100 positive, 100 negative")

    print("\nPairs written successfully!")


if __name__ == "__main__":
    main()
