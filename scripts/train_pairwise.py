"""
Training Script (Unsloth + TRL SFT) for Qwen-VL Mask Grouping

This follows the notebook-style method:
- Build chat-style samples with 2 images + a Yes/No question
- Train with TRL SFTTrainer and UnslothVisionDataCollator

"""

import argparse
import random
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

from src.io.io_utils import load_jsonl, resolve_path, load_image_pil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument("--train-pairs", type=str, default="outputs/m2/pairs_train.jsonl")
    parser.add_argument("--root-dir", type=str, default=".")
    parser.add_argument("--prompt", type=str, default="Do these two crops show the same object? Answer Yes or No.")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit training samples (None = all)")
    parser.add_argument("--shuffle", action="store_true", default=False)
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
    parser.add_argument("--use-gradient-checkpointing", type=str, default="unsloth",
                        help="True/False/'unsloth' for Unsloth checkpointing")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated target modules for LoRA",
    )

    # Training
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None,
                        help="Use instead of max-steps for full training")
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--optim", type=str, default="adamw_8bit")
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--lr-scheduler-type", type=str, default="linear")
    parser.add_argument("--max-length", type=int, default=2048)

    # Output
    parser.add_argument("--output-dir", type=str, default="outputs/unsloth_sft")
    parser.add_argument("--report-to", type=str, default="none",
                        help="e.g. 'wandb' or 'none'")

    return parser.parse_args()


def _build_training_samples(
    pairs_file: Path,
    root_dir: Path,
    prompt: str,
    drop_parts: int,
    force_root_join: bool,
    max_samples: int | None,
    shuffle: bool,
    seed: int,
) -> List[List[Dict[str, Any]]]:
    data = load_jsonl(pairs_file)

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(data)

    if max_samples is not None:
        data = data[:max_samples]

    samples: List[List[Dict[str, Any]]] = []
    for pair in data:
        img1_path = resolve_path(pair["img1"], root_dir, drop_parts, force_root_join)
        img2_path = resolve_path(pair["img2"], root_dir, drop_parts, force_root_join)
        img1 = load_image_pil(img1_path)
        img2 = load_image_pil(img2_path)
        label = "Yes" if int(pair["label"]) == 1 else "No"

        samples.append(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "images", "images": [img1, img2]},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": label}],
                },
            ]
        )
    return samples


def main() -> None:
    args = parse_args()

    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    from trl import SFTTrainer, SFTConfig
    from peft import LoraConfig, get_peft_model

    root_dir = Path(args.root_dir)
    pairs_file = Path(args.train_pairs)

    print("Loading training samples...")
    training_samples = _build_training_samples(
        pairs_file=pairs_file,
        root_dir=root_dir,
        prompt=args.prompt,
        drop_parts=args.drop_path_parts,
        force_root_join=args.force_root_join,
        max_samples=args.max_samples,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    print(f"Loaded {len(training_samples)} samples")

    print("Loading model...")
    model, tokenizer = FastVisionModel.from_pretrained(
        args.model_name,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
    )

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

    config_kwargs: Dict[str, Any] = {}
    # Prefer epochs if provided; otherwise fall back to max_steps.
    if args.epochs is not None:
        config_kwargs["num_train_epochs"] = args.epochs
    elif args.max_steps is not None:
        config_kwargs["max_steps"] = args.max_steps
    else:
        config_kwargs["max_steps"] = 30

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=training_samples,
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

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved LoRA adapters + tokenizer to {output_dir}")


if __name__ == "__main__":
    main()
