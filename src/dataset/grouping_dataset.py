"""
Grouping Dataset for Milestone 4

Loads 8-crop grouping samples where each sample contains:
- 8 crop images (4 from object A, 4 from object B)
- Labels: binary string like "10110100" (anchored: first crop = always "1")

The model learns to output the label string directly.
"""

import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np


class GroupingDataset(Dataset):
    """
    Dataset for 8-crop grouping task.
    
    Each sample contains 8 crops and a binary label string.
    The model should predict which crops belong to the same object as the first (anchor) crop.
    """
    
    def __init__(
        self,
        samples_file: str,
        root_dir: str = ".",
        transform: Optional[Any] = None,
        augment: bool = False,
    ):
        """
        Args:
            samples_file: Path to grouping samples JSONL file
            root_dir: Root directory for resolving crop paths
            transform: Optional torchvision transform
            augment: Whether to apply data augmentation
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.augment = augment
        
        self.samples: List[Dict[str, Any]] = []
        with open(samples_file, "r") as f:
            for line in f:
                self.samples.append(json.loads(line))
        
        print(f"Loaded {len(self.samples)} grouping samples from {samples_file}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        
        # Load all 8 crop images
        images = []
        for crop_path in sample["crops"]:
            full_path = self.root_dir / crop_path
            img = Image.open(full_path).convert("RGB")
            
            if self.transform:
                img = self.transform(img)
            else:
                img = np.array(img).astype(np.float32) / 255.0
                img = torch.from_numpy(img).permute(2, 0, 1)  # HWC -> CHW
            
            images.append(img)
        
        # Stack images: [8, C, H, W]
        images = torch.stack(images, dim=0)
        
        # Labels as string (e.g., "10110100")
        labels_str = sample["labels"]
        
        labels_tensor = torch.tensor([int(c) for c in labels_str], dtype=torch.long)
        
        return {
            "images": images,              # [8, C, H, W]
            "labels_str": labels_str,      # "10110100"
            "labels": labels_tensor,       # [8] tensor of 0/1
            "gid_a": sample["gid_a"],      # Object ID for "1"
            "gid_b": sample["gid_b"],      # Object ID for "0"
            "crop_paths": sample["crops"],
        }


class GroupingDatasetForVLM(Dataset):
    """
    Dataset for VLM-based grouping (e.g., Qwen-VL with Unsloth).
    
    Returns data in chat format suitable for SFTTrainer.
    """
    
    def __init__(
        self,
        samples_file: str,
        root_dir: str = ".",
        prompt: str = None,
        max_samples: Optional[int] = None,
        shuffle: bool = False,
        seed: int = 42,
    ):
        """
        Args:
            samples_file: Path to grouping samples JSONL file
            root_dir: Root directory for resolving crop paths
            prompt: Prompt template for the VLM
            max_samples: Limit number of samples (for quick testing)
            shuffle: Whether to shuffle samples
            seed: Random seed for shuffling
        """
        self.root_dir = Path(root_dir)
        
        if prompt is None:
            self.prompt = (
                "Look at these 8 object crops arranged in a row. "
                "They show parts of exactly 2 different objects. "
                "The FIRST crop (leftmost) is the reference. "
                "For each of the 8 crops, output '1' if it shows the SAME object as the first crop, "
                "or '0' if it shows a DIFFERENT object. "
                "Output ONLY the 8 digits with no spaces, e.g., '10110100'."
            )
        else:
            self.prompt = prompt
        
        # Load samples
        self.samples: List[Dict[str, Any]] = []
        with open(samples_file, "r") as f:
            for line in f:
                self.samples.append(json.loads(line))
        
        if shuffle:
            import random
            rng = random.Random(seed)
            rng.shuffle(self.samples)
        
        if max_samples is not None:
            self.samples = self.samples[:max_samples]
        
        print(f"Loaded {len(self.samples)} grouping samples from {samples_file}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> List[Dict[str, Any]]:
        """
        Returns a chat-style sample for SFTTrainer.
        
        Format compatible with UnslothVisionDataCollator:
        [
            {"role": "user", "content": [{"type": "text", ...}, {"type": "images", ...}]},
            {"role": "assistant", "content": [{"type": "text", "text": "10110100"}]}
        ]
        """
        sample = self.samples[idx]
        
        # Load all 8 images
        images = []
        for crop_path in sample["crops"]:
            full_path = self.root_dir / crop_path
            img = Image.open(full_path).convert("RGB")
            images.append(img)
        
        # Create chat sample
        chat_sample = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.prompt},
                    {"type": "images", "images": images},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample["labels"]}],
            },
        ]
        
        return chat_sample
    
    def get_raw_sample(self, idx: int) -> Dict[str, Any]:
        """Get raw sample data (for debugging/inspection)."""
        return self.samples[idx]


def collate_grouping_samples(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for GroupingDataset.
    
    Stacks images and labels into batches.
    """
    images = torch.stack([b["images"] for b in batch], dim=0)  # [B, 8, C, H, W]
    labels = torch.stack([b["labels"] for b in batch], dim=0)  # [B, 8]
    labels_str = [b["labels_str"] for b in batch]
    gid_a = [b["gid_a"] for b in batch]
    gid_b = [b["gid_b"] for b in batch]
    crop_paths = [b["crop_paths"] for b in batch]
    
    return {
        "images": images,
        "labels": labels,
        "labels_str": labels_str,
        "gid_a": gid_a,
        "gid_b": gid_b,
        "crop_paths": crop_paths,
    }
