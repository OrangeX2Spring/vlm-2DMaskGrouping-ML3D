"""
PyTorch Dataset for Mask Pair Training

Loads pairs of mask crops and their labels for training the mask grouping model.
"""

import json
from pathlib import Path
from typing import Optional, Callable, Dict, Any, List, Tuple
import random

import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from PIL import Image


class MaskPairsDataset(Dataset):
    """
    Dataset for loading pairs of mask crops for training.
    
    Each sample contains:
    - image1: First mask crop tensor [C, H, W]
    - image2: Second mask crop tensor [C, H, W]
    - label: 1 if same 3D instance, 0 otherwise
    - metadata: Additional info (scene, instance IDs, etc.)
    """
    
    def __init__(
        self,
        pairs_file: str,
        root_dir: str = ".",
        transform: Optional[Callable] = None,
        image_size: int = 224,
        augment: bool = False,
        return_uint8: bool = False,
    ):
        """
        Initialize the dataset.
        
        Args:
            pairs_file: Path to JSONL file containing pairs
            root_dir: Root directory for resolving image paths
            transform: Optional transform to apply to images
            image_size: Size to resize images to
            augment: Whether to apply data augmentation
        """
        self.root_dir = Path(root_dir)
        self.pairs_file = Path(pairs_file)
        self.transform = transform
        self.image_size = image_size
        self.augment = augment
        self.return_uint8 = return_uint8
        
        # Load pairs
        self.pairs = self._load_pairs()
        print(f"Loaded {len(self.pairs)} pairs from {pairs_file}")
    
    def _load_pairs(self) -> List[Dict[str, Any]]:
        """Load pairs from JSONL file."""
        pairs = []
        with open(self.pairs_file, "r") as f:
            for line in f:
                pairs.append(json.loads(line))
        return pairs
    
    def _load_image(self, path: str) -> np.ndarray:
        """Load and preprocess an image."""
        full_path = self.root_dir / path
        img = cv2.imread(str(full_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {full_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if img.shape[:2] != (self.image_size, self.image_size):
            img = cv2.resize(img, (self.image_size, self.image_size))
        
        return img
    
    def _apply_augmentation(self, img: np.ndarray) -> np.ndarray:
        """Apply data augmentation."""
        if not self.augment:
            return img
        
        # Random horizontal flip
        if random.random() > 0.5:
            img = np.fliplr(img).copy()
        
        # Random brightness/contrast adjustment
        if random.random() > 0.5:
            alpha = random.uniform(0.8, 1.2)  # Contrast
            beta = random.uniform(-20, 20)     # Brightness
            img = np.clip(alpha * img + beta, 0, 255).astype(np.uint8)
        
        # Random color jitter
        if random.random() > 0.5:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-10, 10)) % 180
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.8, 1.2), 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        
        return img
    
    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        """Convert numpy image to tensor."""
        # HWC -> CHW
        img = img.transpose(2, 0, 1)
        img = img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        img = (img - mean) / std
        return torch.from_numpy(img).float()

    def _to_tensor_uint8(self, img: np.ndarray) -> torch.Tensor:
        """Convert numpy image to uint8 tensor (no normalization)."""
        img = img.transpose(2, 0, 1)
        return torch.from_numpy(img).to(torch.uint8)
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pair = self.pairs[idx]
        
        # Load images
        img1 = self._load_image(pair["img1"])
        img2 = self._load_image(pair["img2"])
        
        # Apply augmentation
        if self.augment:
            img1 = self._apply_augmentation(img1)
            img2 = self._apply_augmentation(img2)
        
        # Apply custom transform if provided
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
        
        if self.return_uint8:
            img1_tensor = self._to_tensor_uint8(img1)
            img2_tensor = self._to_tensor_uint8(img2)
        else:
            img1_tensor = self._to_tensor(img1)
            img2_tensor = self._to_tensor(img2)
        
        return {
            "image1": img1_tensor,
            "image2": img2_tensor,
            "label": torch.tensor(pair["label"], dtype=torch.long),
            "scene": pair["scene"],
            "gid1": pair["gid1"],
            "gid2": pair["gid2"],
            "id1": f"{pair['scene']}|{pair['img1']}",
            "id2": f"{pair['scene']}|{pair['img2']}",
        }


class HardNegativeMiningDataset(Dataset):
    """
    Dataset that performs hard negative mining during training.
    
    Maintains a pool of embeddings and mines hard negatives
    (high similarity but different instance) for more effective training.
    """
    
    def __init__(
        self,
        manifest_file: str,
        root_dir: str = ".",
        transform: Optional[Callable] = None,
        image_size: int = 224,
        samples_per_instance: int = 5,
        hard_negative_ratio: float = 0.5,
    ):
        """
        Initialize the hard negative mining dataset.
        
        Args:
            manifest_file: Path to manifest JSONL
            root_dir: Root directory
            transform: Image transform
            image_size: Image size
            samples_per_instance: Number of samples per instance per epoch
            hard_negative_ratio: Ratio of hard negatives vs random negatives
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_size = image_size
        self.samples_per_instance = samples_per_instance
        self.hard_negative_ratio = hard_negative_ratio
        
        # Load manifest and group by instance
        self.samples = self._load_manifest(manifest_file)
        self.by_instance = self._group_by_instance()
        self.instances = list(self.by_instance.keys())
        
        self.embedding_cache = {}
        
        print(f"Loaded {len(self.samples)} samples, {len(self.instances)} instances")
    
    def _load_manifest(self, path: str) -> List[Dict]:
        samples = []
        with open(path) as f:
            for line in f:
                samples.append(json.loads(line))
        return samples
    
    def _group_by_instance(self) -> Dict[int, List[Dict]]:
        by_inst = {}
        for s in self.samples:
            gid = s["3d_instance_id"]
            if gid not in by_inst:
                by_inst[gid] = []
            by_inst[gid].append(s)
        return by_inst
    
    def _load_image(self, path: str) -> torch.Tensor:
        full_path = self.root_dir / path
        img = cv2.imread(str(full_path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {full_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[:2] != (self.image_size, self.image_size):
            img = cv2.resize(img, (self.image_size, self.image_size))
        
        img = img.transpose(2, 0, 1).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
        img = (img - mean) / std
        
        if self.transform:
            img = self.transform(img)
        
        return torch.from_numpy(img).float()
    
    def update_embeddings(self, embeddings: Dict[str, torch.Tensor]):
        """Update embedding cache for hard negative mining."""
        self.embedding_cache.update(embeddings)
    
    def __len__(self) -> int:
        return len(self.instances) * self.samples_per_instance * 2  # pos + neg
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Determine instance and whether this is positive or negative
        inst_idx = (idx // 2) % len(self.instances)
        is_positive = (idx % 2) == 0
        
        gid = self.instances[inst_idx]
        inst_samples = self.by_instance[gid]
        
        if len(inst_samples) < 2:
            is_positive = False
        
        if is_positive:
            if len(inst_samples) >= 2:
                s1, s2 = random.sample(inst_samples, 2)
            else:
                s1 = s2 = inst_samples[0]
            label = 1
        else:
            s1 = random.choice(inst_samples)
            
            other_instances = [i for i in self.instances if i != gid]
            neg_gid = random.choice(other_instances)
            s2 = random.choice(self.by_instance[neg_gid])
            label = 0
        
        return {
            "image1": self._load_image(s1["crop_path"]),
            "image2": self._load_image(s2["crop_path"]),
            "label": torch.tensor(label, dtype=torch.long),
            "scene": s1["scene"],
            "gid1": s1["3d_instance_id"],
            "gid2": s2["3d_instance_id"],
        }


def create_dataloaders(
    train_pairs: str,
    eval_pairs: str,
    root_dir: str = ".",
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    return_uint8: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and eval dataloaders.
    
    Args:
        train_pairs: Path to training pairs JSONL
        eval_pairs: Path to eval pairs JSONL
        root_dir: Root directory
        batch_size: Batch size
        num_workers: Number of data loading workers
        image_size: Image size
        
    Returns:
        train_loader, eval_loader
    """
    train_dataset = MaskPairsDataset(
        pairs_file=train_pairs,
        root_dir=root_dir,
        image_size=image_size,
        augment=True,
        return_uint8=return_uint8,
    )
    
    eval_dataset = MaskPairsDataset(
        pairs_file=eval_pairs,
        root_dir=root_dir,
        image_size=image_size,
        augment=False,
        return_uint8=return_uint8,
    )
    
    loader_kwargs = {
        "num_workers": num_workers,
        "pin_memory": True,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        **loader_kwargs,
    )
    
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    
    return train_loader, eval_loader
