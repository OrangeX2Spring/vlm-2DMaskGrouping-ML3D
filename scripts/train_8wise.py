"""
Training Script for 8-Crop Grouping Model (Milestone 4)

Uses Qwen-VL (via Unsloth + TRL) to learn direct grouping:
- Input: 8 crop images (4 from object A, 4 from object B)
- Output: Binary string "10110100" (anchored: first crop = "1")

"""

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from src.io.io_utils import load_jsonl, resolve_path, load_image_pil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument("--train-samples", type=str, default="outputs/m4/grouping_train.jsonl")
    parser.add_argument("--root-dir", type=str, default=".")
    parser.add_argument("--prompt", type=str, default=None,
                        help="Custom prompt (default: built-in grouping prompt)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit training samples")
    parser.add_argument("--shuffle", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=3407)

    # Path fixing (to mirror notebook-style path rewrite)
    parser.add_argument("--drop-path-parts", type=int, default=0,
                        help="Drop N leading path parts before joining root-dir")
    parser.add_argument("--force-root-join", action="store_true", default=False,
                        help="Always join root-dir even if paths are absolute")

    # Model / LoRA
    parser.add_argument("--model-name", type=str,
                        default="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit")
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--use-gradient-checkpointing", type=str, default="unsloth")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )

    # Training
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Batch size (keep small due to 8 images per sample)")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None,
                        help="Use instead of max-steps for full training")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--optim", type=str, default="adamw_8bit")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-scheduler-type", type=str, default="cosine")
    parser.add_argument("--max-length", type=int, default=4096,
                        help="Max sequence length (need more for 8 images)")

    # Output
    parser.add_argument("--output-dir", type=str, default="outputs/m4/model")
    parser.add_argument("--report-to", type=str, default="none")

    return parser.parse_args()


def get_default_prompt() -> str:
    """Return the default prompt for grouping task."""
    return (
        "Look at these 8 object crops. They show parts of exactly 2 different objects. "
        "The FIRST crop is the reference. "
        "For each crop, output '1' if it shows the SAME object as the first crop, "
        "or '0' if it shows a DIFFERENT object. "
        "Output ONLY the 8 digits with no spaces, e.g., '10110100'."
    )


def load_samples(
    samples_file: Path,
    root_dir: Path,
    prompt: str,
    drop_parts: int,
    force_root_join: bool,
    max_samples: int | None,
    shuffle: bool,
    seed: int,
) -> List[List[Dict[str, Any]]]:
    """Load grouping samples and convert to chat format."""
    data = load_jsonl(samples_file)

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(data)

    if max_samples is not None:
        data = data[:max_samples]

    samples = []
    for item in data:
        # Load all 8 images
        images = []
        for crop_path in item["crops"]:
            full_path = resolve_path(crop_path, root_dir, drop_parts, force_root_join)
            img = load_image_pil(full_path)
            images.append(img)

        # Create chat sample
        chat_sample = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "images", "images": images},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": item["labels"]}],
            },
        ]
        samples.append(chat_sample)

    return samples


def main() -> None:
    args = parse_args()

    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTTrainer, SFTConfig
    from peft import LoraConfig, get_peft_model

    root_dir = Path(args.root_dir)

    # Default prompt for grouping task
    prompt = args.prompt if args.prompt else get_default_prompt()

    # Load training data
    print("Loading training samples...")
    train_samples = load_samples(
        samples_file=Path(args.train_samples),
        root_dir=root_dir,
        prompt=prompt,
        drop_parts=args.drop_path_parts,
        force_root_join=args.force_root_join,
        max_samples=args.max_samples,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    print(f"Loaded {len(train_samples)} training samples")

    # Load model
    print(f"Loading model: {args.model_name}...")
    model, tokenizer = FastVisionModel.from_pretrained(
        args.model_name,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
    )

    # Apply LoRA
    target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    FastVisionModel.for_training(model)

    # Training config
    config_kwargs: Dict[str, Any] = {}
    if args.epochs is not None:
        config_kwargs["num_train_epochs"] = args.epochs
    elif args.max_steps is not None:
        config_kwargs["max_steps"] = args.max_steps
    else:
        config_kwargs["max_steps"] = 30  # Small default for smoke tests

    # Create trainer
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=train_samples,
        args=SFTConfig(
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            warmup_steps=args.warmup_steps,
            learning_rate=args.learning_rate,
            logging_steps=args.logging_steps,
            optim=args.optim,
            weight_decay=args.weight_decay,
            lr_scheduler_type=args.lr_scheduler_type,
            seed=args.seed,
            output_dir=args.output_dir,
            report_to=args.report_to,
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=args.max_length,
            **config_kwargs,
        ),
    )

    print("Starting training...")
    trainer.train()

    # Save final model
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training config (for evaluation script to use)
    config = {
        "model_name": args.model_name,
        "prompt": prompt,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "num_train_samples": len(train_samples),
    }
    with open(output_dir / "training_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nSaved LoRA adapters + tokenizer to {output_dir}")
    print("Training complete!")


if __name__ == "__main__":
    main()
