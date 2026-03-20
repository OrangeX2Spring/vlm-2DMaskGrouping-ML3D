import json
import numpy as np
import torch
from pathlib import Path
from plyfile import PlyData
import cv2
from tqdm import tqdm
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    RasterizationSettings, MeshRasterizer,
    PerspectiveCameras
)

from src.dataset.splits import REPLICA_SCENES, TRAIN_SCENES, EVAL_SCENES

# Paths relative to project root (script lives in src/dataset/)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = _PROJECT_ROOT / "data" / "replica"
OUTPUT_ROOT = _PROJECT_ROOT / "data" / "replica_processed"

# Pose convention: "w2c" (world-to-camera) or "c2w" (camera-to-world)
POSE_CONVENTION = "c2w"


class ReplicaDatasetGenerator:
    def __init__(self, data_root, output_root):
        self.data_root = Path(data_root)
        self.output_root = Path(output_root)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_mesh_with_labels(self, scene_name):
        """Load mesh point cloud with GT instance labels."""
        mesh_path = self.data_root / scene_name / f"{scene_name}_mesh.ply"
        gt_path = self.data_root / "ground_truth" / f"{scene_name}.txt"

        plydata = PlyData.read(str(mesh_path))
        vertex_data = plydata['vertex']

        vertices = np.stack([
            vertex_data['x'],
            vertex_data['y'],
            vertex_data['z']
        ], axis=1)

        # Load GT labels
        gt_labels = np.loadtxt(str(gt_path), dtype=np.int32)

        # Extract faces if available
        if 'face' in plydata:
            raw_faces = plydata['face']['vertex_indices']
            tris = []
            for f in raw_faces:
                idx = np.asarray(f, dtype=np.int64)
                if idx.ndim != 1 or idx.size < 3:
                    continue
                if idx.size == 3:
                    tris.append(idx)
                else:
                    v0 = idx[0]
                    for k in range(1, idx.size - 1):
                        tris.append(np.array([v0, idx[k], idx[k + 1]], dtype=np.int64))
            if len(tris) == 0:
                print(f"Warning: Faces present but could not triangulate in {mesh_path}")
                faces = None
            else:
                faces = np.stack(tris, axis=0)
        else:
            print(f"Warning: No faces found in {mesh_path}")
            faces = None

        return vertices, faces, gt_labels

    def load_camera_params(self, scene_name, frame_id):
        """Load camera intrinsics and pose."""
        scene_path = self.data_root / scene_name

        # Load intrinsics
        intrinsics = np.loadtxt(scene_path / "intrinsics.txt")
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        # Load pose (4x4 homogeneous transformation matrix)
        pose = np.loadtxt(scene_path / "poses" / f"{frame_id}.txt")

        return {
            'fx': fx, 'fy': fy, 'cx': cx, 'cy': cy,
            'pose': pose  # 4x4 matrix, convention specified by POSE_CONVENTION
        }

    def render_instance_mask(self, vertices, faces, labels, camera_params, img_size=(480, 640),
                              pose_type="c2w"):
        """Render instance segmentation mask using PyTorch3D.

        Args:
            vertices: (N, 3) mesh vertices
            faces: (F, 3) face indices
            labels: (N,) instance labels per vertex
            camera_params: dict with fx, fy, cx, cy, pose
            img_size: (H, W) output image size
            pose_type: "w2c" or "c2w" - how the 4x4 pose matrix is stored
        """
        H, W = img_size

        verts = torch.from_numpy(vertices).float().to(self.device)

        if faces is not None:
            faces_tensor = torch.from_numpy(faces).long().to(self.device)
            if faces_tensor.ndim != 2 or faces_tensor.shape[1] != 3:
                raise ValueError(f"faces must have shape (F,3). Got {tuple(faces_tensor.shape)}")
            faces_tensor = faces_tensor.contiguous()
        else:
            # For point cloud without faces, skip rendering
            return None

        # Create mesh (explicit batch dimension N=1)
        verts_batched = verts.unsqueeze(0)              # (1, V, 3)
        faces_batched = faces_tensor.unsqueeze(0)       # (1, F, 3)
        mesh = Meshes(
            verts=verts_batched,
            faces=faces_batched
        )

        pose = camera_params['pose'].astype(np.float32)

        # Convert to world-to-camera (w2c) transform if needed
        if pose_type == "c2w":
            # Pose is camera-to-world, invert to get w2c
            w2c = np.linalg.inv(pose)
        else:  # w2c
            w2c = pose

        R_w2c = w2c[:3, :3]
        t_w2c = w2c[:3, 3]

        R_pytorch3d = R_w2c.T
        T_pytorch3d = t_w2c

        R_pytorch3d = torch.from_numpy(R_pytorch3d).unsqueeze(0).float().to(self.device)
        T_pytorch3d = torch.from_numpy(T_pytorch3d).unsqueeze(0).float().to(self.device)

        fx, fy = camera_params['fx'], camera_params['fy']
        cx, cy = camera_params['cx'], camera_params['cy']

        focal_length = torch.tensor([[fx, fy]], dtype=torch.float32, device=self.device)
        principal_point = torch.tensor([[cx, cy]], dtype=torch.float32, device=self.device)

        cameras = PerspectiveCameras(
            focal_length=focal_length,
            principal_point=principal_point,
            R=R_pytorch3d,
            T=T_pytorch3d,
            image_size=((H, W),),
            in_ndc=False,
            device=self.device
        )

        # Rasterization settings
        raster_settings = RasterizationSettings(
            image_size=(H, W),
            blur_radius=0.0,
            faces_per_pixel=1,
            cull_backfaces=False,
        )

        rasterizer = MeshRasterizer(
            cameras=cameras,
            raster_settings=raster_settings
        )

        fragments = rasterizer(mesh)

        pix_to_face = fragments.pix_to_face[0, ..., 0]  # [H, W]

        face_labels = labels[faces_tensor.cpu().numpy()]  # [F, 3]
        face_instance_ids = np.array([
            np.bincount(face_labels[i]).argmax()
            for i in range(len(face_labels))
        ])

        instance_mask = np.zeros((H, W), dtype=np.int32)
        valid_pixels = (pix_to_face >= 0).cpu().numpy()
        face_ids = pix_to_face[valid_pixels].cpu().numpy()
        instance_mask[valid_pixels] = face_instance_ids[face_ids]

        instance_mask = np.flipud(np.fliplr(instance_mask))

        return instance_mask

    def extract_mask_info(self, instance_mask):
        """Extract individual mask information (bboxes, areas, etc.)."""
        unique_ids = np.unique(instance_mask)
        unique_ids = unique_ids[unique_ids > 0]  # Exclude background (0)

        masks_info = []
        for inst_id in unique_ids:
            mask_2d = (instance_mask == inst_id).astype(np.uint8)

            # Get bounding box
            ys, xs = np.where(mask_2d)
            if len(xs) == 0:
                continue

            x_min, x_max = xs.min(), xs.max()
            y_min, y_max = ys.min(), ys.max()

            masks_info.append({
                "2d_mask_id": int(inst_id),
                "3d_instance_id": int(inst_id), 
                "bbox": [int(x_min), int(y_min),
                        int(x_max - x_min), int(y_max - y_min)],
                "area": int(mask_2d.sum())
            })

        return masks_info

    def process_scene(self, scene_name, split='train'):
        """Process a single scene and generate all outputs."""
        print(f"\nProcessing scene: {scene_name} ({split})")

        scene_path = self.data_root / scene_name
        output_scene_path = self.output_root / split / scene_name

        (output_scene_path / "masks").mkdir(parents=True, exist_ok=True)
        (output_scene_path / "rgb").mkdir(parents=True, exist_ok=True)

        print("  Loading mesh and GT labels...")
        vertices, faces, gt_labels = self.load_mesh_with_labels(scene_name)

        if faces is None:
            print(f"  Skipping {scene_name}: No faces available for rendering")
            return None

        color_dir = scene_path / "color"
        frame_files = sorted(color_dir.glob("*.jpg")) + sorted(color_dir.glob("*.png"))
        frame_ids = [int(f.stem) for f in frame_files]

        # Sample frames (use every Nth frame to avoid too much data)
        sample_rate = 10
        frame_ids = sorted(frame_ids)[::sample_rate]

        if len(frame_ids) == 0:
            print(f"  Skipping {scene_name}: No frames found")
            return None

        print(f"  Processing {len(frame_ids)} frames (pose convention: {POSE_CONVENTION})...")

        scene_data = {
            "scene": scene_name,
            "split": split,
            "pose_convention": POSE_CONVENTION,
            "views": []
        }

        valid_views = 0
        for frame_id in tqdm(frame_ids, desc=f"  {scene_name}"):
            # Load camera parameters
            camera_params = self.load_camera_params(scene_name, frame_id)

            # Load RGB image to get size
            rgb_path = scene_path / "color" / f"{frame_id}.jpg"
            if not rgb_path.exists():
                rgb_path = scene_path / "color" / f"{frame_id}.png"

            rgb_img = cv2.imread(str(rgb_path))
            if rgb_img is None:
                continue
            img_size = (rgb_img.shape[0], rgb_img.shape[1])

            # Render instance mask
            instance_mask = self.render_instance_mask(
                vertices, faces, gt_labels, camera_params, img_size,
                pose_type=POSE_CONVENTION
            )

            if instance_mask is None:
                continue

            # Check if mask has valid content
            unique_ids = np.unique(instance_mask)
            unique_ids = unique_ids[unique_ids > 0]
            if len(unique_ids) == 0:
                continue

            valid_views += 1

            rgb_out_path = output_scene_path / "rgb" / f"{frame_id}.png"
            cv2.imwrite(str(rgb_out_path), rgb_img)

            mask_path = output_scene_path / "masks" / f"{frame_id}.png"
            cv2.imwrite(str(mask_path), instance_mask.astype(np.uint16))

            masks_info = self.extract_mask_info(instance_mask)

            view_data = {
                "view_id": frame_id,
                "rgb_path": str(rgb_path.relative_to(self.data_root)),
                "rendered_rgb_path": str(rgb_out_path.relative_to(self.output_root)),
                "mask_path": str(mask_path.relative_to(self.output_root)),
                "pose_path": str((scene_path / "poses" / f"{frame_id}.txt").relative_to(self.data_root)),
                "masks_in_view": masks_info
            }

            scene_data["views"].append(view_data)

        if valid_views == 0:
            print(f"  Warning: No valid views generated for {scene_name}")
        else:
            print(f"  Generated {valid_views} valid views")

        # Save scene metadata
        metadata_path = output_scene_path / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(scene_data, f, indent=2)

        print(f"  Saved metadata to {metadata_path}")
        return scene_data

    def generate_all(self):
        """Generate dataset for all scenes."""
        all_metadata = {
            "train": [],
            "eval": []
        }

        # Process training scenes
        for scene in TRAIN_SCENES:
            scene_data = self.process_scene(scene, split='train')
            if scene_data:
                all_metadata["train"].append(scene_data)

        # Process evaluation scenes
        for scene in EVAL_SCENES:
            scene_data = self.process_scene(scene, split='eval')
            if scene_data:
                all_metadata["eval"].append(scene_data)

        overall_metadata_path = self.output_root / "dataset_metadata.json"
        with open(overall_metadata_path, 'w') as f:
            json.dump(all_metadata, f, indent=2)

        print(f"\n✓ Dataset generation complete!")
        print(f"Metadata saved to: {overall_metadata_path}")

        print("\nDataset Statistics:")
        print(f"Training scenes: {len(all_metadata['train'])}")
        print(f"Evaluation scenes: {len(all_metadata['eval'])}")

        total_train_views = sum(len(s["views"]) for s in all_metadata["train"])
        total_eval_views = sum(len(s["views"]) for s in all_metadata["eval"])
        print(f"Total training views: {total_train_views}")
        print(f"Total evaluation views: {total_eval_views}")


if __name__ == "__main__":
    generator = ReplicaDatasetGenerator(DATA_ROOT, OUTPUT_ROOT)
    generator.generate_all()
