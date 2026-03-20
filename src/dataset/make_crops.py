import json
from pathlib import Path
import cv2

from src.io.metadata_io import load_scene_metadata, iter_views
from src.io.image_io import read_rgb, read_mask_uint16
from src.dataset.dataset_utils import keep_instance, fix_bbox_xywh, crop_rgb, crop_mask, apply_binary_mask, pad_to_square, resize, compute_quality_score, is_low_quality_crop
from src.dataset.splits import TRAIN_SCENES, EVAL_SCENES


def process_scene(scene_meta_path, repo_root, processed_root, crops_root, manifest_file):
    """Process a single scene and write crops + manifest entries."""
    scene = load_scene_metadata(scene_meta_path)
    scene_name = scene["scene"]
    split = scene["split"]
    
    count = 0
    for v in iter_views(scene):
        rgb_path = repo_root / "data" / "replica" / v["rgb_path"]
        mask_path = processed_root / v["mask_path"]

        if not rgb_path.exists():
            print(f"Warning: RGB not found: {rgb_path}")
            continue
        if not mask_path.exists():
            print(f"Warning: Mask not found: {mask_path}")
            continue

        rgb = read_rgb(str(rgb_path))
        mask = read_mask_uint16(str(mask_path))

        view_id = v["view_id"]
        for inst in v["masks_in_view"]:
            bbox = fix_bbox_xywh(inst["bbox"])
            area = inst["area"]
            inst_id = inst["2d_mask_id"]
            gid = inst["3d_instance_id"]

            # Quality filtering: reject crops that are too small, upscaled too much, or mostly black
            if not keep_instance(area, bbox, min_area=400, min_wh=20, 
                                 target_size=224, max_upscale_ratio=8.0, min_fill_ratio=0.15):
                continue

            # Compute quality metrics for manifest
            upscale_ratio, fill_ratio = compute_quality_score(bbox, area, target_size=224)

            rgb_crop = crop_rgb(rgb, bbox)
            mask_crop = crop_mask(mask, bbox)
            rgb_crop = apply_binary_mask(rgb_crop, mask_crop, inst_id, bg=0)
            rgb_crop = resize(pad_to_square(rgb_crop), 224)
            if is_low_quality_crop(rgb_crop):
                continue

            out_dir = crops_root / split / scene_name / str(view_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            crop_file = out_dir / f"{inst_id}.png"
            cv2.imwrite(str(crop_file), cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2BGR))

            rec = {
                "crop_path": str(crop_file.relative_to(repo_root)),
                "scene": scene_name,
                "split": split,
                "view_id": view_id,
                "2d_mask_id": int(inst_id),
                "3d_instance_id": int(gid),
                "bbox": bbox,
                "area": int(area),
                "upscale_ratio": round(upscale_ratio, 2),
                "fill_ratio": round(fill_ratio, 3),
                "rgb_path": v["rgb_path"],
                "mask_path": v["mask_path"],
            }
            manifest_file.write(json.dumps(rec) + "\n")
            count += 1
    
    return count


def main():
    repo_root = Path(".")
    processed_root = repo_root / "data" / "replica_processed"
    out_root = repo_root / "outputs" / "m2"
    crops_root = out_root / "crops"
    crops_root.mkdir(parents=True, exist_ok=True)

    manifest_path = out_root / "manifest.jsonl"
    mf = open(manifest_path, "w")

    total_crops = 0
    
    # Process all train scenes
    for scene_name in TRAIN_SCENES:
        scene_meta = processed_root / "train" / scene_name / "metadata.json"
        if not scene_meta.exists():
            print(f"Skipping {scene_name}: metadata not found at {scene_meta}")
            continue
        count = process_scene(scene_meta, repo_root, processed_root, crops_root, mf)
        print(f"Processed {scene_name} (train): {count} crops")
        total_crops += count
    
    # Process all eval scenes
    for scene_name in EVAL_SCENES:
        scene_meta = processed_root / "eval" / scene_name / "metadata.json"
        if not scene_meta.exists():
            print(f"Skipping {scene_name}: metadata not found at {scene_meta}")
            continue
        count = process_scene(scene_meta, repo_root, processed_root, crops_root, mf)
        print(f"Processed {scene_name} (eval): {count} crops")
        total_crops += count

    mf.close()
    print(f"\nWrote {manifest_path} with {total_crops} total crops")

if __name__ == "__main__":
    main()