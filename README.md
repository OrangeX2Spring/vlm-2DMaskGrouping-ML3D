# VLM 2D Mask Grouping

Fine-tune Vision Language Models (Qwen-VL) to group 2D instance masks from multi-view images into consistent 3D object instances.
## Poster
[View Poster](docs/poster.pdf)
## Overview

This project implements a complete pipeline for 3D instance segmentation from multi-view 2D masks:

1. **Data Generation**: Render multi-view RGB images and instance masks from the Replica dataset using PyTorch3D
2. **Crop & Pair Creation**: Extract mask crops and create training pairs with ground truth labels
3. **VLM Fine-tuning**: Fine-tune Qwen-VL with LoRA to predict whether two crops belong to the same 3D object
4. **3D mAP Evaluation**: Generate vertex masks from predictions and compute 3D mAP metrics against ground truth

## Project Structure

```
vlm-2DMaskGrouping/
├── data/
│   ├── replica/                    # Raw Replica dataset
│   │   ├── ground_truth/           # Per-vertex 3D instance labels
│   │   ├── office0/, room0/, ...   # Scene data (color, depth, poses, mesh)
│   └── replica_processed/          # Generated masks and RGB images
│       ├── train/                  # Training scenes (office0-3, room0-1)
│       └── eval/                   # Evaluation scenes (office4, room2)
├── scripts/
│   ├── train_pairwise.py                  # Train pairwise model (Unsloth + TRL)
│   ├── train_8wise.py                     # Train 8-crop grouping model
│   ├── eval_pairwise.py                   # Evaluate pairwise model
│   ├── eval_crops_grouping.py             # Evaluate grouping via soft pairwise (M4)
│   ├── eval_3D_masks.py                   # Compute 3D mAP (vertex-level)
│   └── eval_semantic_instance.py          # Semantic instance eval (optional; needs evaluate.replica)
├── src/dataset/
│   ├── replica_process.py         # Generate masks from Replica (M1)
│   ├── make_crops.py              # Extract mask crops
│   ├── make_pairs.py              # Generate training pairs
│   ├── make_grouping_samples.py  # Generate 8-crop grouping samples
│   ├── check_crop_quality.py     # Crop quality analysis
│   ├── semantic_coverage_check.py # Check train/eval semantic coverage
│   ├── mask_pairs_dataset.py     # PyTorch dataset for pairs
│   └── grouping_dataset.py       # PyTorch dataset for grouping
├── outputs/
│   ├── m2/                         # Crops, manifest, pairs
│   ├── m4/                         # Grouping samples and predictions
│   └── unsloth_sft/                # Trained model checkpoints
└── requirements.txt
```
## Pipeline Details

download the data with the guidance from OpenYOLO3D:
https://github.com/aminebdj/OpenYOLO3D


### Step 1: Data Generation (Milestone 1)

Generate multi-view RGB images and instance masks from Replica using PyTorch3D mesh rasterization.

```bash
python -m src.dataset.replica_process
```

**Input**: Replica dataset in `data/replica/`
```
data/replica/
├── ground_truth/           # Per-vertex 3D instance labels (office0.txt, ...)
├── office0/
│   ├── color/              # RGB images (0.jpg, ...)
│   ├── depth/              # Depth maps (0.png, ...)
│   ├── poses/              # Camera poses (0.txt, ...)
│   ├── intrinsics.txt
│   └── office0_mesh.ply
└── ...
```

**Output**: `data/replica_processed/`
```
data/replica_processed/
├── dataset_metadata.json
├── train/
│   └── office0/
│       ├── metadata.json
│       ├── rgb/            # RGB images
│       └── masks/          # Instance masks
└── eval/
    └── ...
```

**Scene Splits**:
| Split | Scenes |
|-------|--------|
| Training | office0, office1, office2, office3, room0, room1 |
| Evaluation | office4, room2 |

### Step 2: Crop & Pair Creation (Milestone 2)

Extract mask crops and create training pairs with ground truth labels.

```bash
# Create crops from masks
python -m src.dataset.make_crops

# Generate training/eval pairs
python -m src.dataset.make_pairs
```

**Output**: `outputs/m2/`
- `manifest.jsonl` - Metadata for all crops
- `crops/` - Extracted crop images
- `pairs_train.jsonl` - Training pairs
- `pairs_eval.jsonl` - Evaluation pairs

**Pair Format**:
```json
{
  "img1": "outputs/m2/crops/train/office0/0/1.png",
  "img2": "outputs/m2/crops/train/office0/5/3.png",
  "label": 1
}
```

### Step 3: VLM Fine-tuning (Milestone 3)

Fine-tune Qwen-VL with LoRA using Unsloth + TRL for efficient training.

#### Training

```bash
# Quick smoke test (30 steps)
python scripts/train_pairwise.py \
    --train-pairs outputs/m2/pairs_train.jsonl \
    --max-steps 30 \
    --output-dir outputs/unsloth_sft

# Full training(It turns out that 45 steps is optimal, less than 1 epoch.)
python scripts/train_pairwise.py \
    --train-pairs outputs/m2/pairs_train.jsonl \
    --model-name unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit \
    --epochs 3 \
    --batch-size 2 \
    --grad-accum 4 \
    --learning-rate 2e-4 \
    --lora-r 16 \
    --output-dir outputs/unsloth_sft
```

#### Evaluation

```bash
# Evaluate fine-tuned model
python scripts/eval_pairwise.py \
    --eval-pairs outputs/m2/pairs_eval.jsonl \
    --lora-dir outputs/unsloth_sft

# Evaluate baseline (no fine-tuning)
python scripts/eval_pairwise.py \
    --eval-pairs outputs/m2/pairs_eval.jsonl
```

### Step 4: 8-Crop Grouping (Milestone 4)
```bash
# Generate grouping samples
python -m src.dataset.make_grouping_samples \
    --manifest outputs/m2/manifest.jsonl \
    --output-dir outputs/m4

# Evaluate grouping (soft pairwise predictions)
python scripts/eval_crops_grouping.py \
    --eval-samples outputs/m4/grouping_eval.jsonl \
    --lora-dir outputs/m4/model \
    --output outputs/m4/predictions_pairwise_soft.json
```

# Train grouping model
python scripts/train_8wise.py \
    --train-samples outputs/m4/grouping_train.jsonl \
    --model-name unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit \
    --epochs 3 \
    --output-dir outputs/m4/model
**Grouping Format**: 8 crops → soft pairwise predictions aggregated to groups (anchor + top-k)

### Step 5: 3D mAP Evaluation

Compute vertex-level 3D mAP from pairwise grouping predictions.

```bash
# Compute 3D mAP (generates vertex masks from predictions)
python scripts/eval_3D_masks.py \
    --predictions outputs/m4/predictions_pairwise_soft.json \
    --manifest outputs/m2/manifest.jsonl \
    --replica-root ./data/replica \
    --gt-path ./data/replica/ground_truth \
    --eval-3d-map \
    --merge-predictions \
    --output outputs/m4/3d_map_results.json

# Or use pre-generated vertex masks (faster)
python scripts/eval_3D_masks.py \
    --load-vertex-masks outputs/m4/vertex_masks \
    --replica-root ./data/replica \
    --gt-path ./data/replica/ground_truth \
    --eval-3d-map \
    --merge-predictions \
    --output outputs/m4/3d_map_results.json
```
---

## Evaluation Metrics

### Pairwise Metrics (eval_pairwise.py)

| Metric | Description |
|--------|-------------|
| Accuracy | Overall classification accuracy |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | Harmonic mean of precision and recall |

### Grouping Metrics (eval_crops_grouping.py)

| Metric | Description |
|--------|-------------|
| Soft pairwise | Yes/No logits → p_yes, top-k selection per anchor |
| Group quality | Groups derived from anchor + top-k similar crops |

### 3D mAP Metrics (eval_3D_masks.py)

| Metric | Description |
|--------|-------------|
| mAP@25 | Mean AP at 25% IoU threshold |
| mAP@50 | Mean AP at 50% IoU threshold |

---

## Quality Checking

Check the quality of generated crops before training:

```bash
# Check crops from manifest
python -m src.dataset.check_crop_quality --manifest outputs/m2/manifest.jsonl

# Check all PNG files in crops directory
python -m src.dataset.check_crop_quality --crops-dir outputs/m2/crops
```

The script reports on:
- Image statistics (brightness, contrast, pixel distributions)
- Quality issues (too dark, too bright, low contrast, mostly black)
- Upscale ratios and fill ratios
- Per-scene breakdown

---

## Utility Scripts

- **semantic_coverage_check.py** (src.dataset): Verifies that object categories in the eval set also appear in training.

---
## Reference
https://github.com/aminebdj/OpenYOLO3D
