"""
Evaluate Unsloth + TRL SFT Qwen-VL model on eval pairs.

This mirrors the notebook inference:
- Build chat messages with 2 images + prompt
- Generate model output and parse "0"/"1" predictions
- Compute accuracy/precision/recall/F1
"""

import argparse
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image
from tqdm import tqdm
import torch

from src.io.io_utils import load_jsonl, resolve_path, load_image_pil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--eval-pairs", type=str, default="outputs/m2/pairs_eval.jsonl")
    parser.add_argument("--root-dir", type=str, default=".")
    parser.add_argument("--prompt", type=str, default="Do these two crops show the same object? Answer Yes or No.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--shuffle", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=3407)

    parser.add_argument("--drop-path-parts", type=int, default=0)
    parser.add_argument("--force-root-join", action="store_true", default=False)

    parser.add_argument("--base-model-name", type=str,
                        default="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit")
    parser.add_argument("--lora-dir", type=str, default=None,
                        help="Path to saved LoRA adapter directory (omit to use base model)")
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--use-gradient-checkpointing", type=str, default="unsloth")

    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.1)
    parser.add_argument("--unknown-label", type=str, default="Unclear",
                        help="Label when prediction cannot be parsed")
    parser.add_argument("--log-every", type=int, default=50,
                        help="Print progress every N samples")

    return parser.parse_args()


def _load_pairs(
    pairs_file: Path,
    root_dir: Path,
    drop_parts: int,
    force_root_join: bool,
    max_samples: int | None,
    shuffle: bool,
    seed: int,
) -> List[Tuple[Image.Image, Image.Image, str]]:
    data = load_jsonl(pairs_file)

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(data)

    if max_samples is not None:
        data = data[:max_samples]

    out: List[Tuple[Image.Image, Image.Image, str]] = []
    for pair in data:
        img1_path = resolve_path(pair["img1"], root_dir, drop_parts, force_root_join)
        img2_path = resolve_path(pair["img2"], root_dir, drop_parts, force_root_join)
        img1 = load_image_pil(img1_path)
        img2 = load_image_pil(img2_path)
        label = str(pair["label"]).strip()
        out.append((img1, img2, label))
    return out


def _parse_prediction(text: str, unknown_label: str) -> str:
    """Parse model output to extract a binary prediction.

    IMPORTANT: `text` should be the *assistant completion only* (no prompt).

    Accepted outputs (case-insensitive):
      - yes / no
      - 1 / 0

    We parse the first standalone occurrence to avoid matching the prompt
    substring like "Answer Yes or No".
    """
    s = (text or "").strip().lower()

    # Look for first standalone token yes/no/0/1
    m = re.search(r"\b(yes|no|0|1)\b", s)
    if not m:
        return unknown_label

    tok = m.group(1)
    if tok == "yes" or tok == "1":
        return "1"
    if tok == "no" or tok == "0":
        return "0"
    return unknown_label


def _compute_metrics(preds: List[str], labels: List[str]) -> Dict[str, float]:
    if len(preds) != len(labels):
        raise ValueError("preds and labels length mismatch")
    total = len(labels)
    correct = sum(p == t for p, t in zip(preds, labels))

    tp = sum((p == "1") and (t == "1") for p, t in zip(preds, labels))
    fp = sum((p == "1") and (t == "0") for p, t in zip(preds, labels))
    fn = sum((p == "0") and (t == "1") for p, t in zip(preds, labels))

    accuracy = correct / max(1, total)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-8, precision + recall)

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "total": int(total),
        "correct": int(correct),
    }


def main() -> None:
    args = parse_args()

    from unsloth import FastVisionModel
    from peft import PeftModel

    root_dir = Path(args.root_dir)
    pairs_file = Path(args.eval_pairs)

    print("Loading eval pairs...")
    eval_samples = _load_pairs(
        pairs_file=pairs_file,
        root_dir=root_dir,
        drop_parts=args.drop_path_parts,
        force_root_join=args.force_root_join,
        max_samples=args.max_samples,
        shuffle=args.shuffle,
        seed=args.seed,
    )
    print(f"Loaded {len(eval_samples)} samples")

    print("Loading model...")
    model, tokenizer = FastVisionModel.from_pretrained(
        args.base_model_name,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
    )
    if args.lora_dir:
        print(f"Loading LoRA adapters from {args.lora_dir}...")
        model = PeftModel.from_pretrained(model, args.lora_dir)
    else:
        print("No LoRA adapters provided; evaluating base model.")
    FastVisionModel.for_inference(model)
    model.eval()

    preds: List[str] = []
    labels: List[str] = []

    device = "cuda"
    for idx, (img1, img2, label) in enumerate(
        tqdm(eval_samples, desc="Evaluating", unit="sample"), start=1
    ):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img1},
                    {"type": "image", "image": img2},
                    {"type": "text", "text": args.prompt},
                ],
            }
        ]
        input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = tokenizer(
            text=input_text,
            images=[img1, img2],
            add_special_tokens=False,
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
                do_sample=False,
            )
        # Decode ONLY the completion tokens (avoid echoing the prompt)
        prompt_len = inputs["input_ids"].shape[1]
        completion_ids = outputs[:, prompt_len:]
        completion_text = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)[0]

        if idx <= 3:
            print("\n--- DEBUG sample", idx, "---")
            print("completion:", repr(completion_text[:200]))
            print("label:", label)

        preds.append(_parse_prediction(completion_text, args.unknown_label))
        labels.append(label)
        if args.log_every and idx % args.log_every == 0:
            print(f"Processed {idx}/{len(eval_samples)} samples")

    metrics = _compute_metrics(preds, labels)
    unclear = sum(p == args.unknown_label for p in preds)
    print(f"Unclear predictions: {unclear} / {len(preds)}")
    print(
        "Accuracy:  {accuracy:.4f}\n"
        "Precision: {precision:.4f}\n"
        "Recall:    {recall:.4f}\n"
        "F1:        {f1:.4f}".format(**metrics)
    )


if __name__ == "__main__":
    main()
