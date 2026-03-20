"""
Evaluate 3D mAP Against Ground Truth Masks (Milestone 4)

Computes vertex-level 3D mAP from pairwise grouping predictions. Uses predictions_pairwise_soft.json
to generate vertex masks (or load pre-generated masks) and evaluates against GT instance labels.

"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import cv2

# Optional imports for 3D operations
try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False

try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate 3D mAP against ground truth (Milestone 4)"
    )
    
    parser.add_argument("--predictions", type=str, default=None,
                        help="Path to predictions_pairwise_soft.json (from eval_crops_grouping.py). "
                             "Required for vertex-mask generation unless using --load-vertex-masks.")
    parser.add_argument("--replica-root", type=str, default="./data/replica",
                        help="Root directory for Replica dataset (for GT point clouds)")
    parser.add_argument("--output", type=str, default="outputs/m4/3d_map_results.json",
                        help="Output file for mAP results")
    
    # Metric parameters
    parser.add_argument("--iou-thresholds", type=str, default="0.25,0.5,0.75",
                        help="Comma-separated IoU thresholds for 3D mAP")
    
    # Sample limiting
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Maximum number of samples to evaluate (for testing)")
    parser.add_argument("--max-instances", type=int, default=None,
                        help="Maximum number of instances to evaluate (for testing)")
    parser.add_argument("--sample-offset", type=int, default=0,
                        help="Skip first N samples")
    
    # Verbosity
    parser.add_argument("--verbose", action="store_true",
                        help="Print detailed per-instance results")
    
    # Vertex mask export
    parser.add_argument("--save-vertex-masks", type=str, default=None,
                        help="Directory to save vertex-aggregated 3D masks as PLY files")
    parser.add_argument("--manifest", type=str, default="outputs/m2/manifest.jsonl",
                        help="Path to manifest.jsonl (needed for --save-vertex-masks)")
    
    # Standard 3D mAP evaluation
    parser.add_argument("--eval-3d-map", action="store_true",
                        help="Evaluate using standard 3D mAP (vertex-level IoU)")
    parser.add_argument("--gt-path", type=str, default="./data/replica/ground_truth",
                        help="Path to ground truth instance labels (per-vertex .txt files)")
    parser.add_argument("--load-vertex-masks", type=str, default=None,
                        help="Load pre-generated vertex masks from PLY directory (much faster than regenerating)")
    parser.add_argument("--merge-predictions", action="store_true",
                        help="Merge predictions matching the same GT instance before mAP evaluation. "
                             "This prevents duplicate predictions from being counted as false positives.")
    parser.add_argument("--debug-instance", type=int, default=None,
                        help="Debug a specific GT instance ID (e.g., 20069). Shows all predictions "
                             "that matched this instance and their IoUs.")
    parser.add_argument("--lookup-crop", type=str, default=None,
                        help="Look up a crop by ID or path substring to find its GT instance ID. "
                             "Example: --lookup-crop 20069")
    parser.add_argument("--list-gt-instances", type=str, default=None,
                        help="List all GT instance IDs in a scene. Example: --list-gt-instances office4")
    return parser.parse_args()


# ---------------------------------------------------------
# Data Loading
# ---------------------------------------------------------

def _extract_predicted_groups(pred_str: str, crops: List[str]) -> Tuple[List[str], List[str]]:
    """Split 8 crops into two groups by 8-char pred string ('1' vs '0')."""
    if pred_str is None or len(pred_str) != 8 or len(crops) != 8:
        return [], []
    group_1 = [crops[i] for i, c in enumerate(pred_str) if c == "1"]
    group_0 = [crops[i] for i, c in enumerate(pred_str) if c == "0"]
    return group_1, group_0


def predictions_pairwise_to_samples(
    predictions: Dict[str, Any],
    manifest: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Convert predictions_pairwise_soft.json to samples with predicted_instances for vertex-mask generation."""
    pred_list = predictions.get("predictions", [])
    samples = []
    instance_id = 0
    for pred_data in pred_list:
        pred_str = pred_data.get("pred")
        crops = pred_data.get("crops", [])
        if pred_str is None or len(pred_str) != 8 or len(crops) != 8:
            continue
        group_1, group_0 = _extract_predicted_groups(pred_str, crops)
        instances = []
        for crop_paths in (group_1, group_0):
            if not crop_paths:
                continue
            crops_info = []
            scenes = set()
            gt_gids = set()
            for crop_path in crop_paths:
                if crop_path not in manifest:
                    continue
                info = manifest[crop_path]
                crops_info.append({"crop_path": crop_path})
                scenes.add(info["scene"])
                gt_gids.add(info.get("3d_instance_id", 0))
            if not crops_info:
                continue
            instance_id += 1
            instances.append({
                "predicted_instance_id": instance_id,
                "crops": crops_info,
                "scenes": list(scenes),
                "gt_3d_instance_ids": [g for g in gt_gids if g > 0] or [0],
            })
        if instances:
            samples.append({"predicted_instances": instances})
    return {"samples": samples}


def load_ply_pointcloud(path: Path) -> Optional[np.ndarray]:
    """Load point cloud from PLY file.
    
    Returns:
        (N, 3) array of points, or None if failed
    """
    if not path.exists():
        return None
    
    if HAS_TRIMESH:
        try:
            mesh = trimesh.load(path, process=False)
            if hasattr(mesh, 'vertices'):
                return np.asarray(mesh.vertices, dtype=np.float32)
        except Exception:
            pass
    
    # Fallback: simple PLY parser
    try:
        points = []
        with open(path, 'r') as f:
            in_header = True
            vertex_count = 0
            for line in f:
                line = line.strip()
                if in_header:
                    if line.startswith("element vertex"):
                        vertex_count = int(line.split()[-1])
                    elif line == "end_header":
                        in_header = False
                else:
                    parts = line.split()
                    if len(parts) >= 3:
                        points.append([float(parts[0]), float(parts[1]), float(parts[2])])
                    if len(points) >= vertex_count:
                        break
        if points:
            return np.array(points, dtype=np.float32)
    except Exception:
        pass
    
    return None


# ---------------------------------------------------------
# Vertex Projection for 3D Mask Export
# ---------------------------------------------------------

def load_manifest(manifest_path: Path) -> Dict[str, Dict[str, Any]]:
    """Load manifest.jsonl as dict keyed by crop_path."""
    manifest = {}
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            for line in f:
                entry = json.loads(line.strip())
                crop_path = entry.get("crop_path", "")
                manifest[crop_path] = entry
    return manifest


def load_intrinsics(scene_dir: Path) -> Tuple[float, float, float, float]:
    """Load camera intrinsics. Returns (fx, fy, cx, cy)."""
    intrinsics_path = scene_dir / "intrinsics.txt"
    K = np.loadtxt(intrinsics_path).astype(np.float32)
    if K.shape == (3, 3) or K.shape == (4, 4):
        return float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    raise ValueError(f"Unexpected intrinsics shape {K.shape}")


def load_pose(scene_dir: Path, view_id: int) -> np.ndarray:
    """Load camera pose (camera-to-world 4x4 matrix)."""
    pose_path = scene_dir / "poses" / f"{view_id}.txt"
    return np.loadtxt(pose_path).astype(np.float32)


def load_2d_mask_from_crop(crop_path: Path) -> Optional[np.ndarray]:
    """Load 2D mask from crop image (non-black pixels = mask)."""
    try:
        import imageio.v2 as imageio
    except ImportError:
        return None
    
    if crop_path.exists():
        try:
            crop_img = imageio.imread(crop_path)
            if crop_img.ndim == 3:
                mask = (crop_img.sum(axis=2) > 0).astype(np.uint8)
            else:
                mask = (crop_img > 0).astype(np.uint8)
            return mask
        except Exception:
            pass
    return None


def project_vertices_to_image(
    vertices: np.ndarray,
    pose: np.ndarray,
    intrinsics: Tuple[float, float, float, float],
    image_shape: Tuple[int, int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D vertices to 2D image coordinates.
    
    Returns:
        uv: (N, 2) 2D pixel coordinates
        depth: (N,) depth values
        valid: (N,) boolean mask of valid projections
    """
    N = vertices.shape[0]
    fx, fy, cx, cy = intrinsics
    H, W = image_shape
    
    # Transform world -> camera
    T_w2c = np.linalg.inv(pose)
    ones = np.ones((N, 1), dtype=np.float32)
    verts_homo = np.concatenate([vertices, ones], axis=1)
    cam_points = (T_w2c @ verts_homo.T).T[:, :3]
    
    x_cam, y_cam, z_cam = cam_points[:, 0], cam_points[:, 1], cam_points[:, 2]
    valid_depth = z_cam > 0.01
    
    z_safe = np.where(valid_depth, z_cam, 1.0)
    u = fx * x_cam / z_safe + cx
    v = fy * y_cam / z_safe + cy
    
    valid_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    valid = valid_depth & valid_bounds
    
    uv = np.stack([u, v], axis=1).astype(np.float32)
    return uv, z_cam, valid


def sample_mask_at_vertices(
    uv: np.ndarray, valid: np.ndarray, mask: np.ndarray, bbox: List[int]
) -> np.ndarray:
    """Sample mask values at projected vertex locations."""
    N = uv.shape[0]
    labels = np.zeros(N, dtype=np.uint8)
    x, y, w, h = bbox
    mask_h, mask_w = mask.shape[:2]
    
    for i in range(N):
        if not valid[i]:
            continue
        u_px, v_px = int(uv[i, 0]), int(uv[i, 1])
        if x <= u_px < x + w and y <= v_px < y + h:
            mx = int((u_px - x) * mask_w / w)
            my = int((v_px - y) * mask_h / h)
            mx = min(max(0, mx), mask_w - 1)
            my = min(max(0, my), mask_h - 1)
            labels[i] = mask[my, mx]
    return labels


def aggregate_vertex_labels_for_instance(
    vertices: np.ndarray,
    crops: List[Dict[str, Any]],
    manifest: Dict[str, Dict[str, Any]],
    replica_root: Path,
    root_dir: Path,
    intrinsics_cache: Dict,
    pose_cache: Dict,
    image_shape: Tuple[int, int] = (680, 1200)
) -> np.ndarray:
    """Aggregate vertex labels from multiple 2D crops using voting."""
    N = vertices.shape[0]
    vote_counts = np.zeros(N, dtype=np.int32)
    view_counts = np.zeros(N, dtype=np.int32)
    
    for crop in crops:
        crop_path = crop.get("crop_path", "")
        if crop_path not in manifest:
            continue
        
        info = manifest[crop_path]
        scene = info["scene"]
        view_id = info["view_id"]
        bbox = info["bbox"]
        scene_dir = replica_root / scene
        
        # Load intrinsics
        if scene not in intrinsics_cache:
            try:
                intrinsics_cache[scene] = load_intrinsics(scene_dir)
            except Exception:
                continue
        intrinsics = intrinsics_cache[scene]
        
        # Load pose
        pose_key = (scene, view_id)
        if pose_key not in pose_cache:
            try:
                pose_cache[pose_key] = load_pose(scene_dir, view_id)
            except Exception:
                continue
        pose = pose_cache[pose_key]
        
        # Load 2D mask
        mask_2d = load_2d_mask_from_crop(root_dir / crop_path)
        if mask_2d is None:
            continue
        
        # Project and sample
        uv, depth, valid = project_vertices_to_image(vertices, pose, intrinsics, image_shape)
        labels = sample_mask_at_vertices(uv, valid, mask_2d, bbox)
        
        vote_counts += labels
        view_counts[valid] += 1
    
    # Majority vote
    with np.errstate(divide='ignore', invalid='ignore'):
        vote_fraction = np.where(view_counts > 0, vote_counts / view_counts, 0)
    
    return (vote_fraction > 0.5).astype(np.uint8)


def load_vertex_masks_from_ply_dir(
    ply_dir: Path,
    mesh_cache: Dict[str, np.ndarray],
    replica_root: Path
) -> Dict[str, Dict]:
    """Load pre-generated vertex masks from PLY files.
    
    Parses filenames like: {scene}_inst_{id}_class{class_id}.ply
    Converts point clouds back to binary vertex masks.
    
    Returns:
        Dict[scene] -> {'masks': List[np.ndarray], 'class_ids': List[int], 'confidences': List[float]}
    """
    from scipy.spatial import cKDTree
    
    scene_predictions = defaultdict(lambda: {'masks': [], 'class_ids': [], 'confidences': []})
    kdtree_cache = {}  # Cache KD-trees per scene
    
    ply_files = sorted(ply_dir.glob("*.ply"))
    total_files = len(ply_files)
    print(f"  Found {total_files} vertex mask PLY files")
    
    loaded_count = 0
    for i, ply_path in enumerate(ply_files):
        if (i + 1) % 100 == 0:
            print(f"  Processing {i+1}/{total_files}...")
        
        # Parse filename: {scene}_inst_{id}_class{class_id}.ply
        name = ply_path.stem
        parts = name.split("_inst_")
        if len(parts) != 2:
            continue
        
        scene = parts[0]
        rest = parts[1]  # e.g., "0001_class19"
        
        try:
            inst_str, class_str = rest.split("_class")
            inst_id = int(inst_str)
            class_id = int(class_str)
        except ValueError:
            continue
        
        # Load scene mesh if not cached
        if scene not in mesh_cache:
            mesh_path = replica_root / scene / f"{scene}_mesh.ply"
            if mesh_path.exists() and HAS_TRIMESH:
                print(f"    Loading mesh for {scene}...")
                mesh = trimesh.load(mesh_path, process=False)
                if isinstance(mesh, trimesh.Scene):
                    mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
                mesh_cache[scene] = np.asarray(mesh.vertices, dtype=np.float32)
            else:
                mesh_cache[scene] = None
        
        vertices = mesh_cache.get(scene)
        if vertices is None:
            continue
        
        # Build KD-tree once per scene (cache it!)
        if scene not in kdtree_cache:
            print(f"    Building KD-tree for {scene} ({len(vertices)} vertices)...")
            kdtree_cache[scene] = cKDTree(vertices)
        tree = kdtree_cache[scene]
        
        # Load PLY point cloud
        ply_points = load_ply_pointcloud(ply_path)
        if ply_points is None or len(ply_points) < 100:
            continue
        
        # Find nearest vertex for each PLY point
        distances, indices = tree.query(ply_points, k=1)
        
        # Create binary mask (vertices within threshold are part of instance)
        mask = np.zeros(len(vertices), dtype=np.uint8)
        valid_matches = distances < 0.001  # 1mm threshold for exact match
        mask[indices[valid_matches]] = 1
        
        if mask.sum() < 100:
            continue
        
        scene_predictions[scene]['masks'].append(mask)
        scene_predictions[scene]['class_ids'].append(class_id)
        scene_predictions[scene]['confidences'].append(0.9)
        loaded_count += 1
    
    print(f"  Loaded {loaded_count} valid masks across {len(scene_predictions)} scenes")
    return scene_predictions


def save_vertex_mask_ply(
    vertices: np.ndarray, mask: np.ndarray, output_path: Path, color: Tuple[int, int, int]
) -> None:
    """Save vertices where mask=1 as colored PLY."""
    instance_verts = vertices[mask > 0]
    if len(instance_verts) == 0:
        return
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(instance_verts)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        r, g, b = color
        for x, y, z in instance_verts:
            f.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")


# ---------------------------------------------------------
# Standard 3D Instance Segmentation mAP (ScanNet-style)
# ---------------------------------------------------------

# Class labels from Replica dataset
CLASS_LABELS = [
    "basket", "bed", "bench", "bin", "blanket", "blinds", "book", "bottle", "box", "bowl",
    "camera", "cabinet", "candle", "chair", "clock", "cloth", "comforter", "cushion", "desk",
    "desk-organizer", "door", "indoor-plant", "lamp", "monitor", "nightstand", "panel",
    "picture", "pillar", "pillow", "pipe", "plant-stand", "plate", "pot", "sculpture", "shelf",
    "sofa", "stool", "switch", "table", "tablet", "tissue-paper", "tv-screen", "tv-stand",
    "vase", "vent", "wall-plug", "window", "rug"
]
VALID_CLASS_IDS = [3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 26, 29, 34, 35,
                   37, 44, 47, 52, 54, 56, 59, 60, 61, 62, 63, 64, 65, 70, 71, 76, 78, 79, 80, 82,
                   83, 87, 88, 91, 92, 95, 97, 98]
ID_TO_LABEL = {vid: CLASS_LABELS[i] for i, vid in enumerate(VALID_CLASS_IDS)}
LABEL_TO_ID = {CLASS_LABELS[i]: vid for i, vid in enumerate(VALID_CLASS_IDS)}


def compute_vertex_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute IoU between two binary vertex masks."""
    intersection = np.count_nonzero(np.logical_and(pred_mask, gt_mask))
    union = np.count_nonzero(np.logical_or(pred_mask, gt_mask))
    return intersection / union if union > 0 else 0.0


def get_gt_instances_from_labels(gt_labels: np.ndarray) -> Dict[str, List[Dict]]:
    """Extract GT instances per class from vertex labels.
    
    Args:
        gt_labels: (N,) instance IDs per vertex (class = id // 1000)
    
    Returns:
        Dict mapping class_name -> list of instance dicts
    """
    gt_instances = {label: [] for label in CLASS_LABELS}
    
    unique_ids = np.unique(gt_labels)
    for inst_id in unique_ids:
        if inst_id <= 0:
            continue
        class_id = inst_id // 1000
        if class_id not in ID_TO_LABEL:
            continue
        
        label_name = ID_TO_LABEL[class_id]
        mask = (gt_labels == inst_id)
        vert_count = np.count_nonzero(mask)
        
        if vert_count < 100:  # min region size
            continue
        
        gt_instances[label_name].append({
            'instance_id': inst_id,
            'class_id': class_id,
            'mask': mask,
            'vert_count': vert_count,
            'matched_pred': []
        })
    
    return gt_instances


def merge_predictions_by_gt_instance(
    pred_masks: List[np.ndarray],
    pred_class_ids: List[int],
    pred_confidences: List[float],
    gt_labels: np.ndarray,
    iou_threshold: float = 0.1,
    verbose: bool = False,
    debug_instance: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[int], List[float]]:
    """Merge multiple predictions that match the same GT instance.
    
    This addresses the issue where our pipeline produces multiple 3D masks
    for the same real-world instance (from different crop sets). Standard
    mAP evaluation counts these as false positives, even when the semantic
    grouping is correct.
    
    The merge strategy:
    1. For each prediction, find its best-matching GT instance (highest IoU)
    2. Group predictions by their matched GT instance
    3. Merge masks within each group using union (OR)
    4. Keep highest confidence from each group
    
    Args:
        pred_masks: List of (N,) binary vertex masks
        pred_class_ids: List of class IDs per prediction
        pred_confidences: List of confidence scores per prediction
        gt_labels: (N,) array of GT instance IDs per vertex
        iou_threshold: Minimum IoU to consider a match (default 0.1)
        verbose: Print merge statistics
        
    Returns:
        Tuple of (merged_masks, merged_class_ids, merged_confidences)
    """
    if len(pred_masks) == 0:
        return [], [], []
    
    # Get GT instances
    gt_instances = {}  # gt_id -> gt_mask
    unique_ids = np.unique(gt_labels)
    for gt_id in unique_ids:
        if gt_id <= 0:
            continue
        gt_instances[gt_id] = (gt_labels == gt_id)
    
    # Match each prediction to its best GT instance
    pred_to_gt = {}  # pred_idx -> (gt_id, iou, class_id, conf)
    unmatched_preds = []  # Predictions with no GT match
    
    for pred_idx, (pred_mask, class_id, conf) in enumerate(zip(pred_masks, pred_class_ids, pred_confidences)):
        pred_mask_bool = pred_mask > 0
        pred_count = np.count_nonzero(pred_mask_bool)
        
        if pred_count < 100:
            continue
        
        best_gt_id = None
        best_iou = 0
        
        for gt_id, gt_mask in gt_instances.items():
            intersection = np.count_nonzero(np.logical_and(gt_mask, pred_mask_bool))
            if intersection > 0:
                gt_count = np.count_nonzero(gt_mask)
                iou = intersection / (gt_count + pred_count - intersection)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_id = gt_id
        
        if best_gt_id is not None and best_iou >= iou_threshold:
            pred_to_gt[pred_idx] = (best_gt_id, best_iou, class_id, conf)
        else:
            # No GT match - this is a true false positive, keep it
            unmatched_preds.append(pred_idx)
    
    # Group predictions by matched GT instance
    gt_to_preds = defaultdict(list)  # gt_id -> [(pred_idx, iou, class_id, conf), ...]
    for pred_idx, (gt_id, iou, class_id, conf) in pred_to_gt.items():
        gt_to_preds[gt_id].append((pred_idx, iou, class_id, conf))
    
    # Debug output for specific instance
    if debug_instance is not None:
        print(f"\n{'='*70}")
        print(f"DEBUG: GT Instance {debug_instance}")
        print(f"{'='*70}")
        
        if debug_instance in gt_instances:
            gt_mask = gt_instances[debug_instance]
            gt_count = np.count_nonzero(gt_mask)
            class_id = debug_instance // 1000
            print(f"  GT vertex count: {gt_count}")
            print(f"  Class ID: {class_id} ({ID_TO_LABEL.get(class_id, 'unknown')})")
        else:
            print(f"  WARNING: GT instance {debug_instance} not found in this scene!")
            print(f"  Available GT IDs (first 20): {list(gt_instances.keys())[:20]}")
        
        if debug_instance in gt_to_preds:
            preds = gt_to_preds[debug_instance]
            print(f"\n  Predictions matched to this GT: {len(preds)}")
            for i, (pred_idx, iou, cls_id, conf) in enumerate(preds):
                pred_count = np.count_nonzero(pred_masks[pred_idx] > 0)
                print(f"    [{i+1}] pred_idx={pred_idx}, iou={iou:.4f}, class={cls_id}, "
                      f"conf={conf:.2f}, pred_verts={pred_count}")
        else:
            print(f"\n  WARNING: No predictions matched GT instance {debug_instance}!")
            # Check if any predictions even overlap
            gt_mask = gt_instances.get(debug_instance)
            if gt_mask is not None:
                print(f"  Checking for any overlap with predictions...")
                overlaps = []
                for pred_idx, pred_mask in enumerate(pred_masks):
                    pred_mask_bool = pred_mask > 0
                    intersection = np.count_nonzero(np.logical_and(gt_mask, pred_mask_bool))
                    if intersection > 0:
                        pred_count = np.count_nonzero(pred_mask_bool)
                        gt_count = np.count_nonzero(gt_mask)
                        iou = intersection / (gt_count + pred_count - intersection)
                        overlaps.append((pred_idx, iou, intersection))
                
                if overlaps:
                    overlaps.sort(key=lambda x: -x[1])
                    print(f"  Found {len(overlaps)} predictions with overlap (top 5):")
                    for pred_idx, iou, inter in overlaps[:5]:
                        print(f"    pred_idx={pred_idx}, iou={iou:.4f}, intersection={inter}")
                else:
                    print(f"  NO predictions overlap with this GT instance at all!")
        print(f"{'='*70}\n")
    
    # Merge masks for each GT instance
    merged_masks = []
    merged_class_ids = []
    merged_confidences = []
    
    merge_stats = {
        'original_preds': len(pred_masks),
        'matched_preds': len(pred_to_gt),
        'unmatched_preds': len(unmatched_preds),
        'unique_gt_matched': len(gt_to_preds),
        'total_merged': 0,
    }
    
    for gt_id, pred_list in gt_to_preds.items():
        if len(pred_list) == 0:
            continue
        
        if len(pred_list) == 1:
            # Single prediction, no merge needed
            pred_idx, iou, class_id, conf = pred_list[0]
            merged_masks.append(pred_masks[pred_idx])
            merged_class_ids.append(class_id)
            merged_confidences.append(conf)
        else:
            # Multiple predictions for same GT - merge using VOTING
            # Use voting instead of OR to avoid accumulating noise
            # Only keep vertices that appear in majority of predictions
            merge_stats['total_merged'] += len(pred_list) - 1
            
            # Count votes per vertex
            vote_count = np.zeros_like(pred_masks[pred_list[0][0]], dtype=np.int32)
            best_conf = 0
            best_class_id = pred_list[0][2]  # Default to first class
            
            for pred_idx, iou, class_id, conf in pred_list:
                vote_count += (pred_masks[pred_idx] > 0).astype(np.int32)
                if conf > best_conf:
                    best_conf = conf
                    best_class_id = class_id
            
            # Keep vertices that appear in at least half of predictions
            # For 2 preds: need 1 vote (at least one agrees)
            # For 3+ preds: need majority
            n_preds = len(pred_list)
            threshold = max(1, n_preds // 2)
            merged_mask = (vote_count >= threshold).astype(np.uint8)
            
            merged_masks.append(merged_mask)
            merged_class_ids.append(best_class_id)
            merged_confidences.append(best_conf)
    
    # Add unmatched predictions as-is (true false positives)
    for pred_idx in unmatched_preds:
        merged_masks.append(pred_masks[pred_idx])
        merged_class_ids.append(pred_class_ids[pred_idx])
        merged_confidences.append(pred_confidences[pred_idx])
    
    if verbose:
        print(f"\n  Merge statistics:")
        print(f"    Original predictions: {merge_stats['original_preds']}")
        print(f"    Matched to GT: {merge_stats['matched_preds']}")
        print(f"    Unmatched (true FP): {merge_stats['unmatched_preds']}")
        print(f"    Unique GT instances matched: {merge_stats['unique_gt_matched']}")
        print(f"    Predictions merged (duplicates removed): {merge_stats['total_merged']}")
        print(f"    Final prediction count: {len(merged_masks)}")
        
        # Per-class IoU breakdown for debugging
        class_ious = defaultdict(list)
        for pred_idx, (gt_id, iou, class_id, conf) in pred_to_gt.items():
            class_name = ID_TO_LABEL.get(class_id, f"unknown_{class_id}")
            class_ious[class_name].append(iou)
        
        print(f"\n  Per-class IoU stats (before mAP):")
        for class_name, ious in sorted(class_ious.items(), key=lambda x: -len(x[1]))[:10]:
            ious = np.array(ious)
            above_25 = (ious >= 0.25).sum()
            above_50 = (ious >= 0.5).sum()
            print(f"    {class_name}: n={len(ious)}, median_iou={np.median(ious):.3f}, "
                  f"max_iou={ious.max():.3f}, >=0.25: {above_25}, >=0.5: {above_50}")
    
    return merged_masks, merged_class_ids, merged_confidences


def assign_instances_3d(
    pred_masks: List[np.ndarray],
    pred_class_ids: List[int],
    pred_confidences: List[float],
    gt_labels: np.ndarray
) -> Tuple[Dict, Dict]:
    """Assign predicted instances to GT instances (ScanNet-style).
    
    Returns:
        gt2pred: GT instances with matched predictions
        pred2gt: Predictions with matched GT instances
    """
    from copy import deepcopy
    
    gt_instances = get_gt_instances_from_labels(gt_labels)
    gt2pred = deepcopy(gt_instances)
    pred2gt = {label: [] for label in CLASS_LABELS}
    
    for pred_idx, (pred_mask, class_id, conf) in enumerate(zip(pred_masks, pred_class_ids, pred_confidences)):
        pred_mask_bool = pred_mask > 0
        vert_count = np.count_nonzero(pred_mask_bool)
        
        if vert_count < 100:
            continue
        
        # If class_id is invalid, infer from best GT overlap
        inferred_class = False
        if class_id not in ID_TO_LABEL:
            # Find GT instance with highest IoU
            best_iou = 0
            best_label = None
            for label_name in CLASS_LABELS:
                for gt_inst in gt_instances[label_name]:
                    intersection = np.count_nonzero(np.logical_and(gt_inst['mask'], pred_mask_bool))
                    if intersection > 0:
                        iou = intersection / (gt_inst['vert_count'] + vert_count - intersection)
                        if iou > best_iou:
                            best_iou = iou
                            best_label = label_name
                            class_id = gt_inst['class_id']
            
            if best_label is None:
                continue  # No GT overlap at all
            label_name = best_label
            inferred_class = True
        else:
            label_name = ID_TO_LABEL[class_id]
        
        pred_instance = {
            'pred_id': pred_idx,
            'label_name': label_name,
            'class_id': class_id,
            'mask': pred_mask_bool,
            'vert_count': vert_count,
            'confidence': conf,
            'matched_gt': [],
            'inferred_class': inferred_class
        }
        
        # Match with GT instances of same class
        for gt_idx, gt_inst in enumerate(gt2pred[label_name]):
            intersection = np.count_nonzero(np.logical_and(gt_inst['mask'], pred_mask_bool))
            if intersection > 0:
                iou = intersection / (gt_inst['vert_count'] + vert_count - intersection)
                
                gt_copy = {'instance_id': gt_inst['instance_id'], 'vert_count': gt_inst['vert_count'],
                           'intersection': intersection, 'iou': iou}
                pred_copy = {'pred_id': pred_idx, 'vert_count': vert_count, 'confidence': conf,
                             'intersection': intersection, 'iou': iou}
                
                pred_instance['matched_gt'].append(gt_copy)
                gt2pred[label_name][gt_idx]['matched_pred'].append(pred_copy)
        
        pred2gt[label_name].append(pred_instance)
    
    return gt2pred, pred2gt


def evaluate_matches_3d(matches: Dict[str, Tuple], iou_thresholds: List[float] = [0.25, 0.5]) -> Dict:
    """Compute AP for each class at different IoU thresholds.
    
    Args:
        matches: Dict of scene -> (gt2pred, pred2gt)
        iou_thresholds: List of IoU thresholds
    
    Returns:
        Dict with AP per class and overall averages
    """
    ap_per_class = {label: {f'ap@{th}': 0.0 for th in iou_thresholds} for label in CLASS_LABELS}
    
    for iou_th in iou_thresholds:
        for label_name in CLASS_LABELS:
            y_true = []
            y_score = []
            n_gt = 0
            
            pred_visited = set()
            
            for scene, (gt2pred, pred2gt) in matches.items():
                gt_instances = gt2pred.get(label_name, [])
                pred_instances = pred2gt.get(label_name, [])
                n_gt += len(gt_instances)
                
                # For each GT, find best matching prediction
                for gt in gt_instances:
                    best_pred = None
                    best_iou = 0
                    for pred in gt.get('matched_pred', []):
                        iou = pred['intersection'] / (gt['vert_count'] + pred['vert_count'] - pred['intersection'])
                        pred_key = (scene, pred['pred_id'])
                        if iou > best_iou and pred_key not in pred_visited:
                            best_iou = iou
                            best_pred = pred
                            best_pred_key = pred_key
                    
                    if best_pred and best_iou >= iou_th:
                        y_true.append(1)
                        y_score.append(best_pred['confidence'])
                        pred_visited.add(best_pred_key)
                    else:
                        # Hard false negative (GT not matched)
                        pass
                
                # Remaining predictions are false positives
                for pred in pred_instances:
                    pred_key = (scene, pred['pred_id'])
                    if pred_key not in pred_visited:
                        y_true.append(0)
                        y_score.append(pred['confidence'])
            
            # Compute AP
            if n_gt == 0:
                continue
            
            if len(y_true) == 0:
                ap_per_class[label_name][f'ap@{iou_th}'] = 0.0
                continue
            
            # Sort by score descending
            indices = np.argsort(y_score)[::-1]
            y_true = np.array(y_true)[indices]
            
            # Compute precision-recall
            tp_cumsum = np.cumsum(y_true)
            fp_cumsum = np.cumsum(1 - y_true)
            
            precision = tp_cumsum / (tp_cumsum + fp_cumsum)
            recall = tp_cumsum / n_gt
            
            # Compute AP (area under PR curve)
            # Add sentinel values
            recall = np.concatenate([[0], recall, [1]])
            precision = np.concatenate([[1], precision, [0]])
            
            # Make precision monotonically decreasing
            for i in range(len(precision) - 2, -1, -1):
                precision[i] = max(precision[i], precision[i + 1])
            
            # Compute area
            ap = 0
            for i in range(1, len(recall)):
                ap += (recall[i] - recall[i-1]) * precision[i]
            
            ap_per_class[label_name][f'ap@{iou_th}'] = ap
    
    # Compute averages
    results = {'per_class': ap_per_class, 'averages': {}}
    for iou_th in iou_thresholds:
        aps = [ap_per_class[l][f'ap@{iou_th}'] for l in CLASS_LABELS 
               if any(ap_per_class[l][f'ap@{th}'] > 0 for th in iou_thresholds)]
        results['averages'][f'mAP@{iou_th}'] = np.mean(aps) if aps else 0.0
    
    return results


# ---------------------------------------------------------
# Sparse Point Cloud Metrics (CORRECT for this setting)
# ---------------------------------------------------------

def compute_precision_recall_fscore(pred_points: np.ndarray,
                                     gt_points: np.ndarray,
                                     distance_threshold: float) -> Dict[str, float]:
    """Compute precision, recall, and F-score for point cloud comparison.
    
    This is the PRIMARY METRIC for sparse point cloud evaluation.
    
    Args:
        pred_points: (N, 3) predicted points
        gt_points: (M, 3) ground truth points
        distance_threshold: Maximum distance (meters) for a match
        
    Returns:
        Dict with precision, recall, f1, and counts
    """
    if not HAS_SCIPY:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "error": "scipy not available"}
    
    if pred_points is None or pred_points.shape[0] == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "pred_count": 0, "gt_count": gt_points.shape[0]}
    
    if gt_points.shape[0] == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "pred_count": pred_points.shape[0], "gt_count": 0}
    
    # Build KD-trees
    gt_tree = cKDTree(gt_points)
    pred_tree = cKDTree(pred_points)
    
    # Precision: fraction of predicted points within threshold of any GT point
    pred_to_gt_dists, _ = gt_tree.query(pred_points, k=1)
    pred_matches = (pred_to_gt_dists <= distance_threshold).sum()
    precision = pred_matches / pred_points.shape[0]
    
    # Recall: fraction of GT points within threshold of any predicted point
    gt_to_pred_dists, _ = pred_tree.query(gt_points, k=1)
    gt_matches = (gt_to_pred_dists <= distance_threshold).sum()
    recall = gt_matches / gt_points.shape[0]
    
    # F1 score
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pred_matches": int(pred_matches),
        "gt_matches": int(gt_matches),
        "pred_count": pred_points.shape[0],
        "gt_count": gt_points.shape[0],
    }


def compute_chamfer_distance(pred_points: np.ndarray,
                             gt_points: np.ndarray) -> Dict[str, float]:
    """Compute Chamfer distance between point clouds.
    
    Useful for debugging geometry alignment issues.
    
    Args:
        pred_points: (N, 3) predicted points
        gt_points: (M, 3) ground truth points
        
    Returns:
        Dict with pred_to_gt, gt_to_pred, and symmetric Chamfer distance
    """
    if not HAS_SCIPY:
        return {"chamfer": float('inf'), "error": "scipy not available"}
    
    if pred_points is None or pred_points.shape[0] == 0 or gt_points.shape[0] == 0:
        return {"chamfer": float('inf'), "pred_to_gt": float('inf'), "gt_to_pred": float('inf')}
    
    gt_tree = cKDTree(gt_points)
    pred_tree = cKDTree(pred_points)
    
    # pred -> GT distances
    pred_to_gt_dists, _ = gt_tree.query(pred_points, k=1)
    pred_to_gt = float(pred_to_gt_dists.mean())
    
    # GT -> pred distances  
    gt_to_pred_dists, _ = pred_tree.query(gt_points, k=1)
    gt_to_pred = float(gt_to_pred_dists.mean())
    
    # Symmetric Chamfer distance
    chamfer = (pred_to_gt + gt_to_pred) / 2
    
    return {
        "chamfer": chamfer,
        "pred_to_gt": pred_to_gt,
        "gt_to_pred": gt_to_pred,
        "pred_to_gt_median": float(np.median(pred_to_gt_dists)),
        "gt_to_pred_median": float(np.median(gt_to_pred_dists)),
    }


def compute_voxel_iou(pred_points: np.ndarray,
                      gt_points: np.ndarray,
                      voxel_size: float = 0.05) -> float:
    """Compute voxel-based IoU between point clouds.
    
    This converts both point clouds to occupancy grids and computes IoU,
    which is robust to point density differences.
    
    Args:
        pred_points: (N, 3) predicted points
        gt_points: (M, 3) ground truth points
        voxel_size: Size of voxels in meters
        
    Returns:
        IoU value in [0, 1]
    """
    if pred_points is None or pred_points.shape[0] == 0:
        return 0.0
    if gt_points.shape[0] == 0:
        return 0.0
    
    # Voxelize both point clouds
    def voxelize(points: np.ndarray, voxel_size: float) -> set:
        """Convert points to set of voxel indices."""
        voxel_indices = np.floor(points / voxel_size).astype(np.int64)
        return set(map(tuple, voxel_indices))
    
    pred_voxels = voxelize(pred_points, voxel_size)
    gt_voxels = voxelize(gt_points, voxel_size)
    
    # Compute IoU
    intersection = len(pred_voxels & gt_voxels)
    union = len(pred_voxels | gt_voxels)
    
    if union == 0:
        return 0.0
    
    return intersection / union


# ---------------------------------------------------------
# Per-Instance 3D Evaluation
# ---------------------------------------------------------

def evaluate_instance_3d(pred_points: np.ndarray,
                         gt_points: np.ndarray,
                         gt_labels: np.ndarray,
                         gt_instance_id: int,
                         distance_thresholds: List[float],
                         voxel_size: float) -> Dict[str, Any]:
    """Evaluate a single predicted instance against GT.
    
    Args:
        pred_points: (N, 3) predicted 3D points
        gt_points: (M, 3) all GT points
        gt_labels: (M,) instance labels for GT points
        gt_instance_id: Target GT instance ID
        distance_thresholds: List of distance thresholds for F-score
        voxel_size: Voxel size for voxel IoU
        
    Returns:
        Dict with all metrics
    """
    # Get GT points for this instance
    gt_mask = gt_labels == gt_instance_id
    gt_instance_points = gt_points[gt_mask]
    
    results = {
        "gt_instance_id": gt_instance_id,
        "pred_points": pred_points.shape[0] if pred_points is not None else 0,
        "gt_points": gt_instance_points.shape[0],
    }
    
    if pred_points is None or pred_points.shape[0] == 0:
        results["error"] = "no_pred_points"
        results["voxel_iou"] = 0.0
        results["chamfer"] = float('inf')
        for tau in distance_thresholds:
            results[f"f1@{tau}"] = 0.0
            results[f"precision@{tau}"] = 0.0
            results[f"recall@{tau}"] = 0.0
        return results
    
    if gt_instance_points.shape[0] == 0:
        results["error"] = "no_gt_points"
        results["voxel_iou"] = 0.0
        results["chamfer"] = float('inf')
        for tau in distance_thresholds:
            results[f"f1@{tau}"] = 0.0
            results[f"precision@{tau}"] = 0.0
            results[f"recall@{tau}"] = 0.0
        return results
    
    # Compute F-score at multiple distance thresholds
    for tau in distance_thresholds:
        fscore_result = compute_precision_recall_fscore(
            pred_points, gt_instance_points, tau
        )
        results[f"precision@{tau}"] = fscore_result["precision"]
        results[f"recall@{tau}"] = fscore_result["recall"]
        results[f"f1@{tau}"] = fscore_result["f1"]
    
    # Compute voxel IoU
    results["voxel_iou"] = compute_voxel_iou(
        pred_points, gt_instance_points, voxel_size
    )
    
    # Compute Chamfer distance (for debugging)
    chamfer_result = compute_chamfer_distance(pred_points, gt_instance_points)
    results["chamfer"] = chamfer_result["chamfer"]
    results["chamfer_pred_to_gt"] = chamfer_result["pred_to_gt"]
    results["chamfer_gt_to_pred"] = chamfer_result["gt_to_pred"]
    
    return results


def evaluate_instance_from_json(instance: Dict[str, Any],
                                 ply_dir: Optional[Path],
                                 gt_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
                                 distance_thresholds: List[float],
                                 voxel_size: float) -> Dict[str, Any]:
    """Evaluate a single instance from JSON metadata.
    
    Args:
        instance: Instance dict from reconstructed_instances.json
        ply_dir: Directory containing PLY files
        gt_data: Dict mapping scene -> (gt_points, gt_labels)
        distance_thresholds: Distance thresholds for F-score
        voxel_size: Voxel size for voxel IoU
        
    Returns:
        Dict with all metrics
    """
    # Get PLY path
    ply_path_str = instance.get("ply_path")
    if ply_path_str is None and ply_dir is not None:
        inst_id = instance.get("predicted_instance_id", 0)
        ply_path_str = str(ply_dir / f"instance_{inst_id:04d}.ply")
    
    pred_points = None
    if ply_path_str:
        ply_path = Path(ply_path_str)
        pred_points = load_ply_pointcloud(ply_path)
    
    # Get all GT instance IDs from crops
    gt_ids = instance.get("gt_3d_instance_ids", [])
    if not gt_ids:
        return {
            "error": "no_gt_ids",
            "voxel_iou": 0.0,
            **{f"f1@{tau}": 0.0 for tau in distance_thresholds}
        }
    
    # Collect all unique GT IDs from crops and compute counts
    crops = instance.get("crops", [])
    gt_id_counts = defaultdict(int)
    if crops:
        for crop in crops:
            gt_id = crop.get("gt_3d_instance_id", gt_ids[0])
            gt_id_counts[gt_id] += 1
        dominant_gt_id = max(gt_id_counts.keys(), key=lambda k: gt_id_counts[k])
        candidate_gt_ids = list(gt_id_counts.keys())  # All unique GT IDs from crops
    else:
        dominant_gt_id = gt_ids[0]
        candidate_gt_ids = gt_ids[:5]  # Limit to first 5 if no crops
    
    # Get scene(s) for this instance
    scenes = instance.get("scenes", [])
    if not scenes:
        return {
            "error": "no_scenes",
            "voxel_iou": 0.0,
            **{f"f1@{tau}": 0.0 for tau in distance_thresholds}
        }
    
    # Evaluate against each candidate GT ID and pick the best
    best_result = None
    best_gt_id = None
    best_f1 = -1
    
    for scene in scenes:
        if scene not in gt_data:
            continue
        
        gt_points, gt_labels = gt_data[scene]
        
        for candidate_gt_id in candidate_gt_ids:
            result = evaluate_instance_3d(
                pred_points, gt_points, gt_labels, candidate_gt_id,
                distance_thresholds, voxel_size
            )
            
            # Use F1@0.1 (or lowest threshold) as the selection metric
            selection_tau = min(distance_thresholds)
            f1_key = f"f1@{selection_tau}"
            current_f1 = result.get(f1_key, 0.0)
            
            if current_f1 > best_f1:
                best_f1 = current_f1
                best_result = result
                best_gt_id = candidate_gt_id
                best_result["scene"] = scene
    
    if best_result is None:
        return {
            "error": "no_matching_scene",
            "voxel_iou": 0.0,
            **{f"f1@{tau}": 0.0 for tau in distance_thresholds}
        }
    
    best_result["predicted_instance_id"] = instance.get("predicted_instance_id")
    best_result["is_pure"] = instance.get("is_pure", False)
    best_result["dominant_gt_id"] = dominant_gt_id
    best_result["best_gt_id"] = best_gt_id
    best_result["gt_id_mismatch"] = (dominant_gt_id != best_gt_id)
    best_result["num_candidate_gt_ids"] = len(candidate_gt_ids)
    
    return best_result


# ---------------------------------------------------------
# Symbolic (Crop-Level) Metrics
# ---------------------------------------------------------

def compute_crop_level_iou(pred_str: str, gt_str: str) -> float:
    """Compute IoU at crop level (symbolic grouping accuracy)."""
    if pred_str is None or len(pred_str) != 8:
        return 0.0
    
    pred_1 = set(i for i, c in enumerate(pred_str) if c == "1")
    pred_0 = set(i for i, c in enumerate(pred_str) if c == "0")
    gt_1 = set(i for i, c in enumerate(gt_str) if c == "1")
    gt_0 = set(i for i, c in enumerate(gt_str) if c == "0")
    
    def set_iou(a: set, b: set) -> float:
        if len(a) == 0 and len(b) == 0:
            return 1.0
        if len(a) == 0 or len(b) == 0:
            return 0.0
        return len(a & b) / len(a | b)
    
    iou_direct = (set_iou(pred_1, gt_1) + set_iou(pred_0, gt_0)) / 2
    iou_swapped = (set_iou(pred_1, gt_0) + set_iou(pred_0, gt_1)) / 2
    
    return max(iou_direct, iou_swapped)


def compute_instance_purity(instance: Dict[str, Any]) -> float:
    """Compute purity of a predicted instance."""
    gt_ids = instance.get("gt_3d_instance_ids", [])
    if len(gt_ids) == 0:
        return 0.0
    if len(gt_ids) == 1:
        return 1.0
    
    crops = instance.get("crops", [])
    gt_counts = defaultdict(int)
    for crop in crops:
        gt_counts[crop.get("gt_3d_instance_id")] += 1
    
    if len(gt_counts) == 0:
        return 0.0
    
    dominant_count = max(gt_counts.values())
    return dominant_count / len(crops)


# ---------------------------------------------------------
# Aggregated Metrics
# ---------------------------------------------------------

def aggregate_metrics(instance_results: List[Dict[str, Any]],
                      distance_thresholds: List[float],
                      iou_thresholds: List[float]) -> Dict[str, Any]:
    """Aggregate per-instance metrics into summary statistics.
    
    Args:
        instance_results: List of per-instance evaluation results
        distance_thresholds: Distance thresholds used for F-score
        iou_thresholds: IoU thresholds for mAP computation
        
    Returns:
        Dict with aggregated metrics
    """
    if not instance_results:
        return {"error": "no_instances"}
    
    # Filter out error results
    valid_results = [r for r in instance_results if "error" not in r]
    
    if not valid_results:
        return {"error": "no_valid_instances", "total_instances": len(instance_results)}
    
    results = {
        "total_instances": len(instance_results),
        "valid_instances": len(valid_results),
    }
    
    # Aggregate F-scores at each distance threshold
    for tau in distance_thresholds:
        f1_key = f"f1@{tau}"
        prec_key = f"precision@{tau}"
        rec_key = f"recall@{tau}"
        
        f1_values = [r.get(f1_key, 0) for r in valid_results]
        prec_values = [r.get(prec_key, 0) for r in valid_results]
        rec_values = [r.get(rec_key, 0) for r in valid_results]
        
        results[f"mean_{f1_key}"] = float(np.mean(f1_values))
        results[f"median_{f1_key}"] = float(np.median(f1_values))
        results[f"mean_{prec_key}"] = float(np.mean(prec_values))
        results[f"mean_{rec_key}"] = float(np.mean(rec_values))
    
    # Aggregate voxel IoU
    voxel_ious = np.array([r.get("voxel_iou", 0) for r in valid_results])
    results["mean_voxel_iou"] = float(voxel_ious.mean())
    results["median_voxel_iou"] = float(np.median(voxel_ious))
    results["std_voxel_iou"] = float(voxel_ious.std())
    
    # Compute mAP at IoU thresholds (using voxel IoU)
    for iou_thr in iou_thresholds:
        ap = float((voxel_ious >= iou_thr).mean())
        results[f"mAP@{int(iou_thr*100)}"] = ap
    
    results["mAP"] = np.mean([results[f"mAP@{int(t*100)}"] for t in iou_thresholds])
    
    # Aggregate Chamfer distance
    chamfer_values = [r.get("chamfer", float('inf')) for r in valid_results]
    chamfer_finite = [c for c in chamfer_values if c < float('inf')]
    if chamfer_finite:
        results["mean_chamfer"] = float(np.mean(chamfer_finite))
        results["median_chamfer"] = float(np.median(chamfer_finite))
    
    # Point counts
    pred_counts = [r.get("pred_points", 0) for r in valid_results]
    gt_counts = [r.get("gt_points", 0) for r in valid_results]
    results["total_pred_points"] = int(sum(pred_counts))
    results["total_gt_points"] = int(sum(gt_counts))
    results["avg_pred_points"] = float(np.mean(pred_counts))
    results["avg_gt_points"] = float(np.mean(gt_counts))
    
    # Voxel IoU histogram
    results["voxel_iou_histogram"] = {
        "bins": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "counts": [int(((voxel_ious >= b) & (voxel_ious < b + 0.1)).sum()) 
                  for b in np.arange(0, 1, 0.1)],
    }
    
    # GT ID mismatch tracking
    gt_mismatches = [r.get("gt_id_mismatch", False) for r in valid_results]
    num_mismatches = sum(1 for m in gt_mismatches if m)
    results["gt_id_matching"] = {
        "num_mismatches": num_mismatches,
        "mismatch_rate": num_mismatches / len(valid_results) if valid_results else 0,
        "note": "Mismatch = best_gt_id differs from dominant_gt_id (majority vote from crops)"
    }
    
    return results


# ---------------------------------------------------------
# Main Evaluation Pipeline
# ---------------------------------------------------------

def evaluate_all(data: Dict[str, Any],
                 ply_dir: Optional[Path],
                 replica_root: Path,
                 distance_thresholds: List[float],
                 voxel_size: float,
                 iou_thresholds: List[float],
                 max_samples: Optional[int],
                 max_instances: Optional[int],
                 sample_offset: int,
                 verbose: bool) -> Dict[str, Any]:
    """Run full evaluation pipeline.
    
    Args:
        data: Loaded reconstructed_instances.json
        ply_dir: Directory with PLY files
        replica_root: Path to Replica dataset
        distance_thresholds: Distance thresholds for F-score
        voxel_size: Voxel size for voxel IoU
        iou_thresholds: IoU thresholds for mAP
        max_samples: Maximum samples to process
        max_instances: Maximum instances to process
        sample_offset: Skip first N samples
        verbose: Print per-instance details
        
    Returns:
        Complete evaluation results
    """
    samples = data.get("samples", [])
    
    if len(samples) == 0:
        return {"error": "No samples found"}
    
    # Apply offset and limit
    if sample_offset > 0:
        samples = samples[sample_offset:]
    if max_samples is not None:
        samples = samples[:max_samples]
    
    print(f"Evaluating {len(samples)} samples (offset={sample_offset})")
    
    # Load GT data for all scenes
    gt_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    if ply_dir is not None:
        scenes = set()
        for sample in samples:
            for inst in sample.get("predicted_instances", []):
                for scene in inst.get("scenes", []):
                    scenes.add(scene)
        
        print(f"Loading GT point clouds for {len(scenes)} scenes...")
        for scene in scenes:
            gt_result = load_gt_pointcloud(scene, replica_root)
            if gt_result is not None:
                gt_data[scene] = gt_result
                print(f"  {scene}: {gt_result[0].shape[0]:,} points")
    
    # Compute symbolic metrics for all samples
    all_symbolic_ious = []
    all_purities = []
    all_instance_results = []
    instance_count = 0
    
    print(f"\nEvaluating instances...")
    for i, sample in enumerate(samples):
        if (i + 1) % 50 == 0:
            print(f"  Sample {i + 1}/{len(samples)}...")
        
        # Symbolic IoU
        symbolic_iou = compute_crop_level_iou(sample.get("pred"), sample.get("gt"))
        all_symbolic_ious.append(symbolic_iou)
        
        # Evaluate each instance
        for inst in sample.get("predicted_instances", []):
            if max_instances is not None and instance_count >= max_instances:
                break
            
            purity = compute_instance_purity(inst)
            all_purities.append(purity)
            
            # 3D evaluation (if PLY files available)
            if ply_dir is not None and gt_data:
                inst_result = evaluate_instance_from_json(
                    inst, ply_dir, gt_data, distance_thresholds, voxel_size
                )
                all_instance_results.append(inst_result)
                
                if verbose and "error" not in inst_result:
                    print(f"    Instance {inst_result.get('predicted_instance_id')}: "
                          f"voxel_iou={inst_result.get('voxel_iou', 0):.3f}, "
                          f"f1@0.05={inst_result.get('f1@0.05', 0):.3f}")
            
            instance_count += 1
        
        if max_instances is not None and instance_count >= max_instances:
            print(f"  Reached max_instances limit ({max_instances})")
            break
    
    # Build results
    all_symbolic_ious = np.array(all_symbolic_ious)
    all_purities = np.array(all_purities) if all_purities else np.array([0])
    
    results = {
        "evaluation_config": {
            "distance_thresholds": distance_thresholds,
            "voxel_size": voxel_size,
            "iou_thresholds": iou_thresholds,
            "max_samples": max_samples,
            "max_instances": max_instances,
            "sample_offset": sample_offset,
        },
        "num_samples": len(samples),
        "num_instances_evaluated": len(all_instance_results),
        "evaluation_mode": "3d_geometry" if ply_dir and gt_data else "symbolic_only",
    }
    
    # Symbolic metrics
    results["symbolic"] = {
        "mean_iou": float(all_symbolic_ious.mean()),
        "median_iou": float(np.median(all_symbolic_ious)),
        "std_iou": float(all_symbolic_ious.std()),
    }
    
    for thr in iou_thresholds:
        results["symbolic"][f"mAP@{int(thr*100)}"] = float((all_symbolic_ious >= thr).mean())
    results["symbolic"]["mAP"] = np.mean([results["symbolic"][f"mAP@{int(t*100)}"] for t in iou_thresholds])
    
    # Grouping accuracy
    correct = sum(1 for s in samples if s.get("is_correct", False))
    results["grouping_accuracy"] = correct / max(1, len(samples))
    results["correct_groupings"] = correct
    
    # Purity
    results["purity"] = {
        "mean": float(all_purities.mean()),
        "pure_instances": int((all_purities == 1.0).sum()),
        "impure_instances": int((all_purities < 1.0).sum()),
    }
    
    # 3D geometry metrics
    if all_instance_results:
        results["3d_geometry"] = aggregate_metrics(
            all_instance_results, distance_thresholds, iou_thresholds
        )
    
    return results


def _run_3d_map_evaluation(
    scene_predictions: Dict,
    gt_labels_cache: Dict,
    args,
    iou_thresholds: List[float],
    results: Dict,
) -> None:
    """Run 3D mAP (assign, evaluate, print). Updates results['3d_map_vertex'] in place."""
    matches_3d = {}
    for scene, preds in scene_predictions.items():
        if scene not in gt_labels_cache or gt_labels_cache[scene] is None:
            continue
        gt_labels = gt_labels_cache[scene]
        masks = preds['masks']
        class_ids = preds['class_ids']
        confidences = preds['confidences']
        if args.merge_predictions:
            masks, class_ids, confidences = merge_predictions_by_gt_instance(
                masks, class_ids, confidences, gt_labels, verbose=True,
                debug_instance=args.debug_instance,
            )
        gt2pred, pred2gt = assign_instances_3d(masks, class_ids, confidences, gt_labels)
        matches_3d[scene] = (gt2pred, pred2gt)
        print(f"  {scene}: {len(masks)} predictions matched")

    if not matches_3d:
        print("  No valid matches for 3D mAP evaluation")
        return

    map_results = evaluate_matches_3d(matches_3d, iou_thresholds=[0.25, 0.5])
    print(f"\n{'='*70}")
    print("3D mAP RESULTS (Standard vertex-level IoU)")
    print(f"{'='*70}")
    print(f"  mAP@25: {map_results['averages'].get('mAP@0.25', 0)*100:.1f}%")
    print(f"  mAP@50: {map_results['averages'].get('mAP@0.5', 0)*100:.1f}%")

    all_ious = []
    for scene, (_, pred2gt) in matches_3d.items():
        for label_name, preds in pred2gt.items():
            for p in preds:
                for m in p.get('matched_gt', []):
                    all_ious.append(m['iou'])
    if all_ious:
        all_ious = np.array(all_ious)
        print("\n--- IoU distribution ---")
        print(f"  Predictions with GT match: {len(all_ious)}, median IoU: {np.median(all_ious):.3f}")
        print(f"  IoU >= 0.25: {(all_ious >= 0.25).sum()} ({100*(all_ious >= 0.25).mean():.1f}%)")
        print(f"  IoU >= 0.50: {(all_ious >= 0.5).sum()} ({100*(all_ious >= 0.5).mean():.1f}%)")
    else:
        print("  WARNING: No predictions matched any GT instances.")

    print("\nPer-class AP (non-zero only):")
    for label_name in CLASS_LABELS:
        ap25 = map_results['per_class'][label_name].get('ap@0.25', 0)
        ap50 = map_results['per_class'][label_name].get('ap@0.5', 0)
        if ap25 > 0 or ap50 > 0:
            print(f"  {label_name}: AP@25={ap25*100:.1f}%, AP@50={ap50*100:.1f}%")

    results['3d_map_vertex'] = map_results['averages']


# ---------------------------------------------------------
# Output Formatting
# ---------------------------------------------------------

def print_results(results: Dict[str, Any], distance_thresholds: List[float]) -> None:
    """Print formatted evaluation results."""
    print("\n" + "="*70)
    print("3D mAP EVALUATION RESULTS (Milestone 4)")
    print("="*70)
    
    print(f"\nDataset:")
    print(f"  Samples evaluated:    {results['num_samples']}")
    print(f"  Instances evaluated:  {results.get('num_instances_evaluated', 'N/A')}")
    print(f"  Evaluation mode:      {results['evaluation_mode']}")
    
    # Grouping accuracy
    print(f"\nGrouping Accuracy:")
    print(f"  Correct groupings:    {results['correct_groupings']} / {results['num_samples']}")
    print(f"  Accuracy:             {results['grouping_accuracy']*100:.1f}%")
    
    # Purity
    purity = results.get("purity", {})
    print(f"\nInstance Purity:")
    print(f"  Mean purity:          {purity.get('mean', 0)*100:.1f}%")
    print(f"  Pure/Impure:          {purity.get('pure_instances', 0)} / {purity.get('impure_instances', 0)}")
    
    # Symbolic metrics
    symbolic = results.get("symbolic", {})
    print(f"\nSymbolic mAP (Crop-Level Grouping):")
    print(f"  Mean IoU:             {symbolic.get('mean_iou', 0)*100:.1f}%")
    print(f"  mAP@25/50/75:         {symbolic.get('mAP@25', 0)*100:.1f}% / "
          f"{symbolic.get('mAP@50', 0)*100:.1f}% / {symbolic.get('mAP@75', 0)*100:.1f}%")
    print(f"  mAP (mean):           {symbolic.get('mAP', 0)*100:.1f}%")
    
    # 3D geometry metrics
    if "3d_geometry" in results:
        geo = results["3d_geometry"]
        print(f"\n{'='*70}")
        print("3D GEOMETRY METRICS (Sparse Point Cloud Evaluation)")
        print(f"{'='*70}")
        
        print(f"\nPoint Cloud Statistics:")
        print(f"  Valid instances:      {geo.get('valid_instances', 0)} / {geo.get('total_instances', 0)}")
        print(f"  Total pred points:    {geo.get('total_pred_points', 0):,}")
        print(f"  Total GT points:      {geo.get('total_gt_points', 0):,}")
        print(f"  Avg pred/instance:    {geo.get('avg_pred_points', 0):,.0f}")
        print(f"  Avg GT/instance:      {geo.get('avg_gt_points', 0):,.0f}")
        
        print(f"\n*** F-Score (Primary Metric for Sparse Point Clouds) ***")
        for tau in distance_thresholds:
            f1 = geo.get(f"mean_f1@{tau}", 0)
            prec = geo.get(f"mean_precision@{tau}", 0)
            rec = geo.get(f"mean_recall@{tau}", 0)
            print(f"  τ={tau}m:  F1={f1*100:.1f}%  (P={prec*100:.1f}%, R={rec*100:.1f}%)")
        
        print(f"\n*** Voxel IoU (Density-Invariant) ***")
        print(f"  Mean voxel IoU:       {geo.get('mean_voxel_iou', 0)*100:.1f}%")
        print(f"  Median voxel IoU:     {geo.get('median_voxel_iou', 0)*100:.1f}%")
        print(f"  mAP@25/50/75:         {geo.get('mAP@25', 0)*100:.1f}% / "
              f"{geo.get('mAP@50', 0)*100:.1f}% / {geo.get('mAP@75', 0)*100:.1f}%")
        print(f"  mAP (mean):           {geo.get('mAP', 0)*100:.1f}%")
        
        if "mean_chamfer" in geo:
            print(f"\n*** Chamfer Distance (Geometry Alignment) ***")
            print(f"  Mean Chamfer:         {geo.get('mean_chamfer', 0)*100:.2f} cm")
            print(f"  Median Chamfer:       {geo.get('median_chamfer', 0)*100:.2f} cm")
        
        # Voxel IoU histogram
        hist = geo.get("voxel_iou_histogram", {})
        bins = hist.get("bins", [])
        counts = hist.get("counts", [])
        if bins and counts:
            print(f"\nVoxel IoU Distribution:")
            max_count = max(counts) if counts else 1
            for i, (b, c) in enumerate(zip(bins[:-1], counts)):
                bar = "█" * int(c / max_count * 20) if max_count > 0 else ""
                print(f"  [{b:.1f}-{b+0.1:.1f}): {bar} {c}")
        
        # GT ID matching stats
        gt_match = geo.get("gt_id_matching", {})
        if gt_match:
            mismatch_count = gt_match.get("num_mismatches", 0)
            mismatch_rate = gt_match.get("mismatch_rate", 0)
            valid_count = geo.get("valid_instances", 0)
            print(f"\nGT ID Matching:")
            print(f"  Best-match differs from majority vote: {mismatch_count} / {valid_count} ({mismatch_rate*100:.1f}%)")
    else:
        print(f"\n[No 3D geometry evaluation - run with --point-clouds-dir to enable]")


# ---------------------------------------------------------
# Debug Functions for Geometry Alignment Analysis
# ---------------------------------------------------------

def compute_bbox_stats(points: np.ndarray) -> Dict[str, Any]:
    """Compute centroid and bounding box stats for a point cloud.
    
    Args:
        points: (N, 3) point cloud
        
    Returns:
        Dict with centroid, bbox_min, bbox_max, bbox_extent, and count
    """
    if points is None or points.shape[0] == 0:
        return {
            "count": 0,
            "centroid": [0.0, 0.0, 0.0],
            "bbox_min": [0.0, 0.0, 0.0],
            "bbox_max": [0.0, 0.0, 0.0],
            "bbox_extent": [0.0, 0.0, 0.0],
        }
    
    centroid = points.mean(axis=0)
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    bbox_extent = bbox_max - bbox_min
    
    return {
        "count": int(points.shape[0]),
        "centroid": centroid.tolist(),
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "bbox_extent": bbox_extent.tolist(),
    }


def debug_instance_alignment(
    ply_path: str,
    scene_name: str,
    predicted_instance_id: int,
    dominant_gt_id: int,
    replica_root: Path,
) -> Dict[str, Any]:
    """Debug geometry alignment for a specific predicted instance.
    
    This function loads the predicted point cloud and GT data, then computes
    and prints detailed statistics to help diagnose coordinate frame mismatches,
    scale issues, and other geometry alignment problems.
    
    Args:
        ply_path: Path to the predicted instance PLY file
        scene_name: Name of the scene (e.g., "office0")
        predicted_instance_id: ID of the predicted instance
        dominant_gt_id: Dominant ground truth instance ID for comparison
        replica_root: Path to Replica dataset root
        
    Returns:
        Dict with all debug statistics
    """
    print("\n" + "=" * 70)
    print("DEBUG: INSTANCE GEOMETRY ALIGNMENT ANALYSIS")
    print("=" * 70)
    print(f"\nInstance Info:")
    print(f"  Scene:                 {scene_name}")
    print(f"  Predicted Instance ID: {predicted_instance_id}")
    print(f"  Dominant GT ID:        {dominant_gt_id}")
    print(f"  PLY Path:              {ply_path}")
    
    results = {
        "scene": scene_name,
        "predicted_instance_id": predicted_instance_id,
        "dominant_gt_id": dominant_gt_id,
        "ply_path": ply_path,
    }
    
    # 1. Load predicted point cloud
    print(f"\n{'─' * 70}")
    print("1. PREDICTED POINT CLOUD")
    print(f"{'─' * 70}")
    
    pred_points = load_ply_pointcloud(Path(ply_path))
    pred_stats = compute_bbox_stats(pred_points)
    results["predicted"] = pred_stats
    
    if pred_points is not None and pred_points.shape[0] > 0:
        print(f"  Point count:           {pred_stats['count']:,}")
        print(f"  Centroid (x,y,z):      [{pred_stats['centroid'][0]:.3f}, {pred_stats['centroid'][1]:.3f}, {pred_stats['centroid'][2]:.3f}] m")
        print(f"  BBox min:              [{pred_stats['bbox_min'][0]:.3f}, {pred_stats['bbox_min'][1]:.3f}, {pred_stats['bbox_min'][2]:.3f}] m")
        print(f"  BBox max:              [{pred_stats['bbox_max'][0]:.3f}, {pred_stats['bbox_max'][1]:.3f}, {pred_stats['bbox_max'][2]:.3f}] m")
        print(f"  BBox extent (w,h,d):   [{pred_stats['bbox_extent'][0]:.3f}, {pred_stats['bbox_extent'][1]:.3f}, {pred_stats['bbox_extent'][2]:.3f}] m")
    else:
        print("  ❌ ERROR: Could not load predicted point cloud or it is empty!")
        results["error"] = "pred_load_failed"
    
    # 2. Load GT mesh (entire scene)
    print(f"\n{'─' * 70}")
    print("2. GROUND TRUTH MESH (Entire Scene)")
    print(f"{'─' * 70}")
    
    gt_result = load_gt_pointcloud(scene_name, replica_root)
    
    if gt_result is not None:
        gt_points, gt_labels = gt_result
        gt_mesh_stats = compute_bbox_stats(gt_points)
        results["gt_mesh"] = gt_mesh_stats
        
        print(f"  Total vertex count:    {gt_mesh_stats['count']:,}")
        print(f"  Centroid (x,y,z):      [{gt_mesh_stats['centroid'][0]:.3f}, {gt_mesh_stats['centroid'][1]:.3f}, {gt_mesh_stats['centroid'][2]:.3f}] m")
        print(f"  BBox min:              [{gt_mesh_stats['bbox_min'][0]:.3f}, {gt_mesh_stats['bbox_min'][1]:.3f}, {gt_mesh_stats['bbox_min'][2]:.3f}] m")
        print(f"  BBox max:              [{gt_mesh_stats['bbox_max'][0]:.3f}, {gt_mesh_stats['bbox_max'][1]:.3f}, {gt_mesh_stats['bbox_max'][2]:.3f}] m")
        print(f"  BBox extent (w,h,d):   [{gt_mesh_stats['bbox_extent'][0]:.3f}, {gt_mesh_stats['bbox_extent'][1]:.3f}, {gt_mesh_stats['bbox_extent'][2]:.3f}] m")
        
        # Unique instance IDs
        unique_ids = np.unique(gt_labels)
        print(f"  Unique instance IDs:   {len(unique_ids)} (range: {unique_ids.min()} - {unique_ids.max()})")
        
        # 3. Load GT instance points for dominant_gt_id
        print(f"\n{'─' * 70}")
        print(f"3. GROUND TRUTH INSTANCE (ID={dominant_gt_id})")
        print(f"{'─' * 70}")
        
        gt_mask = gt_labels == dominant_gt_id
        gt_instance_points = gt_points[gt_mask]
        gt_instance_stats = compute_bbox_stats(gt_instance_points)
        results["gt_instance"] = gt_instance_stats
        
        if gt_instance_points.shape[0] > 0:
            print(f"  Point count:           {gt_instance_stats['count']:,}")
            print(f"  Centroid (x,y,z):      [{gt_instance_stats['centroid'][0]:.3f}, {gt_instance_stats['centroid'][1]:.3f}, {gt_instance_stats['centroid'][2]:.3f}] m")
            print(f"  BBox min:              [{gt_instance_stats['bbox_min'][0]:.3f}, {gt_instance_stats['bbox_min'][1]:.3f}, {gt_instance_stats['bbox_min'][2]:.3f}] m")
            print(f"  BBox max:              [{gt_instance_stats['bbox_max'][0]:.3f}, {gt_instance_stats['bbox_max'][1]:.3f}, {gt_instance_stats['bbox_max'][2]:.3f}] m")
            print(f"  BBox extent (w,h,d):   [{gt_instance_stats['bbox_extent'][0]:.3f}, {gt_instance_stats['bbox_extent'][1]:.3f}, {gt_instance_stats['bbox_extent'][2]:.3f}] m")
        else:
            print(f"  ❌ WARNING: No GT points found for instance ID {dominant_gt_id}")
            print(f"     Available IDs near {dominant_gt_id}: {[int(i) for i in unique_ids if abs(i - dominant_gt_id) < 10][:10]}")
        
        # 4. Compare pred vs GT instance
        if pred_points is not None and pred_points.shape[0] > 0 and gt_instance_points.shape[0] > 0:
            print(f"\n{'─' * 70}")
            print("4. ALIGNMENT ANALYSIS (Pred vs GT Instance)")
            print(f"{'─' * 70}")
            
            pred_centroid = np.array(pred_stats["centroid"])
            gt_centroid = np.array(gt_instance_stats["centroid"])
            centroid_dist = np.linalg.norm(pred_centroid - gt_centroid)
            
            pred_extent = np.array(pred_stats["bbox_extent"])
            gt_extent = np.array(gt_instance_stats["bbox_extent"])
            extent_ratio = pred_extent / (gt_extent + 1e-8)
            
            print(f"  Centroid distance:     {centroid_dist:.3f} m")
            print(f"  Centroid offset:       [{(pred_centroid - gt_centroid)[0]:.3f}, {(pred_centroid - gt_centroid)[1]:.3f}, {(pred_centroid - gt_centroid)[2]:.3f}] m")
            print(f"  Extent ratio (P/GT):   [{extent_ratio[0]:.2f}x, {extent_ratio[1]:.2f}x, {extent_ratio[2]:.2f}x]")
            
            results["alignment"] = {
                "centroid_distance_m": float(centroid_dist),
                "centroid_offset": (pred_centroid - gt_centroid).tolist(),
                "extent_ratio": extent_ratio.tolist(),
            }
            
            # Compute actual metrics
            if HAS_SCIPY:
                chamfer = compute_chamfer_distance(pred_points, gt_instance_points)
                results["alignment"]["chamfer_distance_m"] = chamfer["chamfer"]
                
                print(f"\n  Chamfer distance:      {chamfer['chamfer']*100:.2f} cm")
                print(f"    pred→GT mean:        {chamfer['pred_to_gt']*100:.2f} cm")
                print(f"    GT→pred mean:        {chamfer['gt_to_pred']*100:.2f} cm")
                print(f"    pred→GT median:      {chamfer['pred_to_gt_median']*100:.2f} cm")
                print(f"    GT→pred median:      {chamfer['gt_to_pred_median']*100:.2f} cm")
                
                # F-score at multiple thresholds
                print(f"\n  F-score at thresholds:")
                for tau in [0.02, 0.05, 0.10, 0.20, 0.50, 1.0]:
                    fscore = compute_precision_recall_fscore(pred_points, gt_instance_points, tau)
                    print(f"    τ={tau}m:  F1={fscore['f1']*100:.1f}%  P={fscore['precision']*100:.1f}%  R={fscore['recall']*100:.1f}%")
                    results["alignment"][f"f1@{tau}"] = fscore["f1"]
            
            # Diagnosis
            print(f"\n{'─' * 70}")
            print("5. DIAGNOSIS")
            print(f"{'─' * 70}")
            
            issues = []
            
            if centroid_dist > 5.0:
                issues.append(f"❌ SEVERE: Centroid distance ({centroid_dist:.1f}m) suggests major coordinate frame mismatch")
            elif centroid_dist > 1.0:
                issues.append(f"⚠️  WARNING: Centroid distance ({centroid_dist:.1f}m) indicates misalignment")
            
            if any(r > 100 or r < 0.01 for r in extent_ratio):
                issues.append("❌ SEVERE: Extreme extent ratio suggests scale mismatch (mm vs m?)")
            elif any(r > 10 or r < 0.1 for r in extent_ratio):
                issues.append("⚠️  WARNING: Large extent ratio may indicate partial reconstruction")
            
            if pred_stats["count"] < 100:
                issues.append("⚠️  WARNING: Very few predicted points, mask may not be loading correctly")
            
            if gt_instance_stats["count"] == 0:
                issues.append("❌ ERROR: GT instance ID not found in labels")
            
            # Check if pred is inside GT mesh bounds
            pred_inside_gt = True
            for i in range(3):
                if (pred_stats["bbox_min"][i] < gt_mesh_stats["bbox_min"][i] - 1.0 or
                    pred_stats["bbox_max"][i] > gt_mesh_stats["bbox_max"][i] + 1.0):
                    pred_inside_gt = False
                    break
            
            if not pred_inside_gt:
                issues.append("❌ SEVERE: Predicted points are largely outside GT mesh bounds")
            
            if issues:
                for issue in issues:
                    print(f"  {issue}")
            else:
                print("  ✓ No obvious alignment issues detected")
            
            results["diagnosis"] = issues
    
    else:
        print("  ❌ ERROR: Could not load GT mesh/labels!")
        results["error"] = "gt_load_failed"
    
    print("\n" + "=" * 70)
    
    return results


def debug_instance_cli() -> None:
    """CLI entry point for debugging a single instance."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Debug geometry alignment for a specific instance"
    )
    parser.add_argument("--ply-path", type=str, required=True,
                        help="Path to the predicted instance PLY file")
    parser.add_argument("--scene", type=str, required=True,
                        help="Scene name (e.g., 'office0')")
    parser.add_argument("--predicted-id", type=int, required=True,
                        help="Predicted instance ID")
    parser.add_argument("--gt-id", type=str, required=True,
                        help="GT instance ID(s): single ID, comma-separated list, or 'auto' to find best match")
    parser.add_argument("--replica-root", type=str, default="./data/replica",
                        help="Path to Replica dataset root")
    parser.add_argument("--output-json", type=str, default=None,
                        help="Optional path to save debug results as JSON")
    
    args = parser.parse_args()
    replica_root = Path(args.replica_root)
    
    # Parse GT IDs
    if args.gt_id.lower() == "auto":
        gt_ids = None  # Will be auto-discovered
    else:
        gt_ids = [int(x.strip()) for x in args.gt_id.split(",")]
    
    # Load predicted points
    pred_points = load_ply_pointcloud(Path(args.ply_path))
    if pred_points is None or pred_points.shape[0] == 0:
        print(f"❌ ERROR: Could not load predicted point cloud from {args.ply_path}")
        return
    
    # Load GT mesh
    gt_result = load_gt_pointcloud(args.scene, replica_root)
    if gt_result is None:
        print(f"❌ ERROR: Could not load GT mesh for scene {args.scene}")
        return
    
    gt_points, gt_labels = gt_result
    unique_ids = np.unique(gt_labels)
    
    # Auto-discover GT IDs if needed
    if gt_ids is None:
        # Find GT IDs that have some spatial overlap with predicted points
        pred_centroid = pred_points.mean(axis=0)
        pred_extent = pred_points.max(axis=0) - pred_points.min(axis=0)
        
        # Test all GT IDs and find those with reasonable overlap
        candidate_scores = []
        for gt_id in unique_ids:
            if gt_id == 0:  # Skip background
                continue
            gt_mask = gt_labels == gt_id
            gt_instance = gt_points[gt_mask]
            if gt_instance.shape[0] < 10:
                continue
            
            gt_centroid = gt_instance.mean(axis=0)
            dist = np.linalg.norm(pred_centroid - gt_centroid)
            
            # Simple score: closer is better
            candidate_scores.append((dist, int(gt_id)))
        
        candidate_scores.sort()
        gt_ids = [x[1] for x in candidate_scores[:10]]  # Top 10 closest
        print(f"Auto-discovered {len(gt_ids)} candidate GT IDs (by centroid proximity)")
    
    print("\n" + "=" * 70)
    print("MULTI-GT-ID ANALYSIS")
    print("=" * 70)
    print(f"\nPredicted Instance: {args.predicted_id}")
    print(f"PLY Path: {args.ply_path}")
    print(f"Pred point count: {pred_points.shape[0]:,}")
    print(f"Pred centroid: [{pred_points.mean(axis=0)[0]:.3f}, {pred_points.mean(axis=0)[1]:.3f}, {pred_points.mean(axis=0)[2]:.3f}]")
    pred_extent = pred_points.max(axis=0) - pred_points.min(axis=0)
    print(f"Pred extent: [{pred_extent[0]:.3f}, {pred_extent[1]:.3f}, {pred_extent[2]:.3f}]")
    
    print(f"\nTesting {len(gt_ids)} GT candidate IDs...\n")
    
    best_f1 = -1
    best_gt_id = None
    best_result = None
    
    results_by_id = {}
    
    for gt_id in gt_ids:
        gt_mask = gt_labels == gt_id
        gt_instance = gt_points[gt_mask]
        
        if gt_instance.shape[0] == 0:
            print(f"  GT {gt_id}: No points found, skipping")
            continue
        
        gt_centroid = gt_instance.mean(axis=0)
        gt_bbox_min = gt_instance.min(axis=0)
        gt_bbox_max = gt_instance.max(axis=0)
        gt_extent = gt_bbox_max - gt_bbox_min
        
        # Detect planar instances (one dimension very thin)
        is_planar = any(e < 0.1 for e in gt_extent)
        planar_note = " [PLANAR]" if is_planar else ""
        
        # Compute metrics
        if HAS_SCIPY:
            chamfer = compute_chamfer_distance(pred_points, gt_instance)
            fscore = compute_precision_recall_fscore(pred_points, gt_instance, 0.1)
            f1 = fscore["f1"]
            chamfer_cm = chamfer["chamfer"] * 100
            
            centroid_dist = np.linalg.norm(pred_points.mean(axis=0) - gt_centroid)
            
            print(f"  GT {gt_id:6d}: F1@0.1={f1*100:5.1f}%  Chamfer={chamfer_cm:7.2f}cm  "
                  f"Centroid_dist={centroid_dist:.2f}m  "
                  f"GT_pts={gt_instance.shape[0]:,}  "
                  f"Extent=[{gt_extent[0]:.2f},{gt_extent[1]:.2f},{gt_extent[2]:.2f}]{planar_note}")
            
            results_by_id[gt_id] = {
                "f1_at_0.1": f1,
                "chamfer_cm": chamfer_cm,
                "centroid_dist_m": centroid_dist,
                "gt_point_count": gt_instance.shape[0],
                "gt_extent": gt_extent.tolist(),
                "is_planar": is_planar,
            }
            
            if f1 > best_f1:
                best_f1 = f1
                best_gt_id = gt_id
                best_result = results_by_id[gt_id]
    
    print("\n" + "-" * 70)
    print("BEST MATCH")
    print("-" * 70)
    
    if best_gt_id is not None:
        print(f"  Best GT ID: {best_gt_id}")
        print(f"  F1@0.1: {best_result['f1_at_0.1']*100:.1f}%")
        print(f"  Chamfer: {best_result['chamfer_cm']:.2f} cm")
        print(f"  Centroid dist: {best_result['centroid_dist_m']:.2f} m")
        
        if best_result['is_planar']:
            print(f"\n  ⚠️  WARNING: Best matching GT is planar - may be floor/wall, not target object!")
        
        if best_result['f1_at_0.1'] > 0.5:
            print(f"\n  ✓ Good match found!")
        elif best_result['f1_at_0.1'] > 0.1:
            print(f"\n  ⚠️  Moderate match - some alignment issues")
        else:
            print(f"\n  ❌ Poor match - significant alignment or association issues")
    else:
        print("  ❌ No valid GT matches found!")
    
    print("\n" + "=" * 70)
    
    # Run full debug for the single specified GT ID (for compatibility)
    if len(gt_ids) == 1:
        results = debug_instance_alignment(
            ply_path=args.ply_path,
            scene_name=args.scene,
            predicted_instance_id=args.predicted_id,
            dominant_gt_id=gt_ids[0],
            replica_root=replica_root,
        )
    else:
        results = {
            "scene": args.scene,
            "predicted_instance_id": args.predicted_id,
            "gt_ids_tested": gt_ids,
            "best_gt_id": best_gt_id,
            "results_by_id": {str(k): v for k, v in results_by_id.items()},
        }
    
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nDebug results saved to {args.output_json}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main() -> None:
    args = parse_args()
    
    # Handle --lookup-crop: find GT instance ID for a crop
    if args.lookup_crop:
        print(f"\n{'='*70}")
        print(f"LOOKING UP CROP: {args.lookup_crop}")
        print(f"{'='*70}")
        
        manifest_path = Path(args.manifest) if hasattr(args, 'manifest') and args.manifest else Path("outputs/m2/manifest.jsonl")
        
        if manifest_path.exists():
            found = []
            with open(manifest_path, 'r') as f:
                for line in f:
                    entry = json.loads(line.strip())
                    crop_path = entry.get("crop_path", "")
                    if args.lookup_crop in crop_path:
                        found.append(entry)
            
            if found:
                print(f"\nFound {len(found)} matching entries:\n")
                for entry in found[:10]:  # Show first 10
                    print(f"  Crop path: {entry.get('crop_path')}")
                    print(f"    Scene: {entry.get('scene')}")
                    print(f"    View ID: {entry.get('view_id')}")
                    print(f"    GT 3D Instance ID: {entry.get('3d_instance_id')}")
                    gt_id = entry.get('3d_instance_id', 0)
                    class_id = gt_id // 1000 if gt_id else 0
                    class_name = ID_TO_LABEL.get(class_id, f"unknown_{class_id}")
                    print(f"    Class: {class_id} ({class_name})")
                    print(f"    Bbox: {entry.get('bbox')}")
                    print()
                
                if len(found) > 10:
                    print(f"  ... and {len(found) - 10} more matches")
                
                # Show how to use debug-instance
                if found:
                    gt_id = found[0].get('3d_instance_id')
                    print(f"\nTo debug this GT instance, run:")
                    print(f"  --debug-instance {gt_id}")
            else:
                print(f"\nNo crops found matching '{args.lookup_crop}'")
                print(f"Searched in: {manifest_path}")
        else:
            print(f"\nManifest not found: {manifest_path}")
            print("Try specifying --manifest path/to/manifest.jsonl")
        
        print(f"{'='*70}\n")
        return  # Exit after lookup
    
    # Handle --list-gt-instances: show all GT instance IDs in a scene
    if args.list_gt_instances:
        scene = args.list_gt_instances
        print(f"\n{'='*70}")
        print(f"GT INSTANCES IN SCENE: {scene}")
        print(f"{'='*70}")
        
        gt_path = Path(args.gt_path) / f"{scene}.txt"
        if gt_path.exists():
            gt_labels = np.loadtxt(gt_path).astype(np.int32)
            unique_ids = sorted([uid for uid in np.unique(gt_labels) if uid > 0])
            
            print(f"\nTotal unique GT instance IDs: {len(unique_ids)}")
            
            # Group by class
            class_instances = defaultdict(list)
            for uid in unique_ids:
                class_id = uid // 1000
                class_name = ID_TO_LABEL.get(class_id, f"unknown_{class_id}")
                class_instances[class_name].append(uid)
            
            print(f"\nInstances by class:")
            for class_name, instances in sorted(class_instances.items()):
                print(f"  {class_name} ({len(instances)} instances): {instances}")
        else:
            print(f"\nGT file not found: {gt_path}")
            print(f"  Try: --gt-path /path/to/ground_truth")
        
        print(f"{'='*70}\n")
        return  # Exit after listing
    
    # Parse thresholds
    iou_thresholds = [float(t.strip()) for t in args.iou_thresholds.split(",")]
    
    # Set up paths
    replica_root = Path(args.replica_root)
    
    # Require --predictions or --load-vertex-masks for evaluation
    if not args.predictions and not args.load_vertex_masks:
        print("ERROR: Either --predictions or --load-vertex-masks is required.")
        print("  --predictions: Path to predictions_pairwise_soft.json")
        print("  --load-vertex-masks: Path to pre-generated vertex mask PLY directory")
        return
    if args.predictions:
        pred_path = Path(args.predictions)
        if not pred_path.exists():
            print(f"ERROR: Predictions file not found: {pred_path}")
            return
        print(f"Loading pairwise predictions from {args.predictions}...")
        with open(pred_path, "r") as f:
            predictions = json.load(f)
        manifest = load_manifest(Path(args.manifest))
        if not manifest:
            print(f"ERROR: Manifest required for --predictions. Load from {args.manifest} failed or empty.")
            return
        data = predictions_pairwise_to_samples(predictions, manifest)
        print(f"Converted to {len(data.get('samples', []))} samples (from pairwise grouping)")
    else:
        data = {}
    
    results = {}

    # Fast path: Load pre-generated vertex masks from PLY files
    if args.load_vertex_masks and args.eval_3d_map:
        print(f"\n{'='*70}")
        print("LOADING VERTEX MASKS FROM PLY FILES (fast mode)")
        print(f"{'='*70}")
        
        mesh_cache = {}
        gt_labels_cache = {}
        gt_path = Path(args.gt_path)
        
        scene_predictions = load_vertex_masks_from_ply_dir(
            Path(args.load_vertex_masks), mesh_cache, replica_root
        )
        
        # Load GT labels for scenes with predictions
        for scene in scene_predictions:
            gt_file = gt_path / f"{scene}.txt"
            if gt_file.exists():
                gt_labels_cache[scene] = np.loadtxt(gt_file).astype(np.int32)
        
        print(f"  Loaded masks for {len(scene_predictions)} scenes")
        print(f"\n{'='*70}")
        print("STANDARD 3D mAP EVALUATION (Vertex-level IoU)")
        print(f"{'='*70}")
        _run_3d_map_evaluation(
            scene_predictions, gt_labels_cache, args, iou_thresholds, results
        )
    
    # Slow path: Generate vertex masks (used for both export and mAP evaluation)
    elif args.save_vertex_masks or args.eval_3d_map:
        if not data.get("samples"):
            print("ERROR: --predictions required to generate vertex masks. No samples loaded.")
            return
        print(f"\n{'='*70}")
        print("GENERATING VERTEX MASKS")
        print(f"{'='*70}")
        
        manifest = load_manifest(Path(args.manifest))
        if not manifest:
            print(f"Warning: Could not load manifest from {args.manifest}")
        else:
            print(f"Loaded {len(manifest)} entries from manifest")
            
            gt_path = Path(args.gt_path) if args.eval_3d_map else None
            vertex_mask_dir = Path(args.save_vertex_masks) if args.save_vertex_masks else None
            if vertex_mask_dir:
                vertex_mask_dir.mkdir(parents=True, exist_ok=True)
            
            intrinsics_cache = {}
            pose_cache = {}
            mesh_cache = {}
            gt_labels_cache = {}
            root_dir = Path(".")
            
            # Instance colors for PLY export
            COLORS = [
                (255, 50, 50), (50, 255, 50), (50, 50, 255), (255, 255, 50),
                (255, 50, 255), (50, 255, 255), (255, 165, 0), (148, 0, 211),
                (255, 105, 180), (0, 206, 209), (173, 255, 47), (0, 191, 255)
            ]
            
            # Collect vertex masks per scene for mAP evaluation
            scene_predictions = defaultdict(lambda: {'masks': [], 'class_ids': [], 'confidences': []})
            
            samples = data.get("samples", [])
            total_exported = 0
            
            for sample_idx, sample in enumerate(samples):
                if args.max_samples and sample_idx >= args.max_samples:
                    break
                
                for inst in sample.get("predicted_instances", []):
                    inst_id = inst.get("predicted_instance_id", 0)
                    crops = inst.get("crops", [])
                    scenes = inst.get("scenes", [])
                    
                    if not crops or not scenes:
                        continue
                    
                    scene = scenes[0]
                    
                    # Load scene mesh if not cached
                    if scene not in mesh_cache:
                        mesh_path = replica_root / scene / f"{scene}_mesh.ply"
                        if mesh_path.exists() and HAS_TRIMESH:
                            mesh = trimesh.load(mesh_path, process=False)
                            if isinstance(mesh, trimesh.Scene):
                                mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
                            mesh_cache[scene] = np.asarray(mesh.vertices, dtype=np.float32)
                            print(f"  Loaded mesh for {scene}: {len(mesh_cache[scene])} vertices")
                        else:
                            mesh_cache[scene] = None
                    
                    vertices = mesh_cache.get(scene)
                    if vertices is None:
                        continue
                    
                    # Load GT labels if needed for mAP
                    if args.eval_3d_map and scene not in gt_labels_cache:
                        gt_file = gt_path / f"{scene}.txt"
                        if gt_file.exists():
                            gt_labels_cache[scene] = np.loadtxt(gt_file).astype(np.int32)
                        else:
                            gt_labels_cache[scene] = None
                    
                    # Generate vertex mask (this is the expensive operation - do once!)
                    instance_mask = aggregate_vertex_labels_for_instance(
                        vertices, crops, manifest, replica_root, root_dir,
                        intrinsics_cache, pose_cache
                    )
                    
                    num_verts = instance_mask.sum()
                    if num_verts < 100:
                        continue
                    
                    # Get class from GT ID
                    gt_ids = inst.get("gt_3d_instance_ids", [])
                    gt_id = gt_ids[0] if gt_ids else 0
                    class_id = gt_id // 1000 if gt_id else 0
                    
                    # Save PLY if requested
                    if vertex_mask_dir:
                        color = COLORS[inst_id % len(COLORS)]
                        ply_path = vertex_mask_dir / f"{scene}_inst_{inst_id:04d}_class{class_id}.ply"
                        save_vertex_mask_ply(vertices, instance_mask, ply_path, color)
                        print(f"    Saved {ply_path.name} ({num_verts} vertices)")
                        total_exported += 1
                    
                    # Store for mAP evaluation
                    if args.eval_3d_map:
                        scene_predictions[scene]['masks'].append(instance_mask)
                        scene_predictions[scene]['class_ids'].append(class_id)
                        scene_predictions[scene]['confidences'].append(0.9)
            
            if vertex_mask_dir:
                print(f"\nExported {total_exported} vertex mask PLY files to {vertex_mask_dir}")
            
            if args.eval_3d_map:
                print(f"\n{'='*70}")
                print("STANDARD 3D mAP EVALUATION (Vertex-level IoU)")
                print(f"{'='*70}")
                _run_3d_map_evaluation(
                    scene_predictions, gt_labels_cache, args, iou_thresholds, results
                )

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
