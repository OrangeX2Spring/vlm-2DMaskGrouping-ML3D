"""
Evaluate Grouping via Soft Pairwise Predictions with Top-K Selection (Milestone 4)

Uses soft probability scores instead of hard Yes/No decoding:
- Extract logits for "Yes" and "No" tokens
- Compute p_yes = softmax([logit_yes, logit_no])
- Use top-3 selection (anchor + top-3 = 4 crops per group)


"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
from src.io.io_utils import load_jsonl, resolve_path, load_image_pil
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn.functional as F


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument("--eval-samples", type=str, default="outputs/m4/grouping_eval.jsonl")
    parser.add_argument("--root-dir", type=str, default=".")
    parser.add_argument("--prompt", type=str,
                        default="Do these two crops show the same object? Answer Yes or No.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--shuffle", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=3407)

    # Path fixing
    parser.add_argument("--drop-path-parts", type=int, default=0)
    parser.add_argument("--force-root-join", action="store_true", default=False)

    # Model
    parser.add_argument("--base-model-name", type=str,
                        default="unsloth/Qwen3-VL-2B-Instruct-unsloth-bnb-4bit")
    parser.add_argument("--lora-dir", type=str, default=None)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--use-gradient-checkpointing", type=str, default="unsloth")

    # Soft decoding options
    parser.add_argument("--top-k", type=int, default=3,
                        help="Select top-k most similar crops (anchor + top-k = group size)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="If set, use threshold instead of top-k (e.g., 0.3)")
    parser.add_argument("--fallback-to-hard", action="store_true", default=True,
                        help="Fall back to hard decoding if logit extraction fails")

    # Generation (for fallback)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=50)

    # Debug
    parser.add_argument("--debug", action="store_true",
                        help="Enable verbose debug output for logit extraction")
    parser.add_argument("--debug-samples", type=int, default=3,
                        help="Number of samples to show detailed debug output")

    # Output
    parser.add_argument("--output", type=str, default="outputs/m4/predictions_pairwise_soft.json")

    return parser.parse_args()


def load_samples(samples_file: Path, root_dir: Path, drop_parts: int,
                 force_root_join: bool, max_samples: int | None,
                 shuffle: bool, seed: int) -> List[Dict[str, Any]]:
    data = load_jsonl(samples_file)

    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(data)

    if max_samples is not None:
        data = data[:max_samples]

    for item in data:
        item["_resolved_paths"] = [
            resolve_path(p, root_dir, drop_parts, force_root_join)
            for p in item["crops"]
        ]

    return data


def get_yes_no_token_ids(tokenizer) -> Tuple[List[int], List[int]]:
    """Get token IDs for Yes/No variations."""
    yes_tokens = []
    no_tokens = []

    # Handle Qwen3VLProcessor - access underlying tokenizer
    actual_tokenizer = tokenizer
    if hasattr(tokenizer, 'tokenizer'):
        actual_tokenizer = tokenizer.tokenizer
        print(f"  Using tokenizer.tokenizer: {type(actual_tokenizer)}")
    elif hasattr(tokenizer, '_tokenizer'):
        actual_tokenizer = tokenizer._tokenizer
        print(f"  Using tokenizer._tokenizer: {type(actual_tokenizer)}")
    else:
        print(f"  Using tokenizer directly: {type(actual_tokenizer)}")
    
    # Method 1: Try convert_tokens_to_ids (works for most HF tokenizers)
    if hasattr(actual_tokenizer, 'convert_tokens_to_ids'):
        print("  Trying convert_tokens_to_ids...")
        for word in ["Yes", "yes", "▁Yes", "▁yes"]:
            try:
                token_id = actual_tokenizer.convert_tokens_to_ids(word)
                if token_id is not None and token_id != actual_tokenizer.unk_token_id:
                    yes_tokens.append(token_id)
                    print(f"    '{word}' -> {token_id}")
            except Exception:
                pass

        for word in ["No", "no", "▁No", "▁no"]:
            try:
                token_id = actual_tokenizer.convert_tokens_to_ids(word)
                if token_id is not None and token_id != actual_tokenizer.unk_token_id:
                    no_tokens.append(token_id)
                    print(f"    '{word}' -> {token_id}")
            except Exception:
                pass

    # Method 2: Try encode method
    if not yes_tokens and hasattr(actual_tokenizer, 'encode'):
        print("  Trying encode method...")
        for word in ["Yes", "yes", " Yes", " yes"]:
            try:
                tokens = actual_tokenizer.encode(word, add_special_tokens=False)
                if tokens:
                    yes_tokens.append(tokens[0])
                    print(f"    '{word}' -> {tokens[0]}")
            except Exception as e:
                pass

        for word in ["No", "no", " No", " no"]:
            try:
                tokens = actual_tokenizer.encode(word, add_special_tokens=False)
                if tokens:
                    no_tokens.append(tokens[0])
                    print(f"    '{word}' -> {tokens[0]}")
            except Exception as e:
                pass

    # Method 3: Try get_vocab
    if not yes_tokens and hasattr(actual_tokenizer, 'get_vocab'):
        print("  Trying get_vocab...")
        try:
            vocab = actual_tokenizer.get_vocab()
            for word in ["Yes", "yes", "▁Yes", "▁yes", " Yes", " yes"]:
                if word in vocab:
                    yes_tokens.append(vocab[word])
                    print(f"    '{word}' -> {vocab[word]}")
            for word in ["No", "no", "▁No", "▁no", " No", " no"]:
                if word in vocab:
                    no_tokens.append(vocab[word])
                    print(f"    '{word}' -> {vocab[word]}")
        except Exception as e:
            print(f"    get_vocab failed: {e}")

    # Remove duplicates
    yes_tokens = list(set(yes_tokens))
    no_tokens = list(set(no_tokens))

    if not yes_tokens or not no_tokens:
        print(f"  WARNING: Could not find token IDs!")
        print(f"  Tokenizer type: {type(tokenizer)}")
        print(f"  Actual tokenizer type: {type(actual_tokenizer)}")
        if hasattr(actual_tokenizer, '__dict__'):
            print(f"  Attributes: {list(actual_tokenizer.__dict__.keys())[:10]}")

    return yes_tokens, no_tokens


def extract_yes_no_probability(
    model,
    tokenizer,
    img1: Image.Image,
    img2: Image.Image,
    prompt: str,
    device: str,
    yes_token_ids: List[int],
    no_token_ids: List[int],
    debug: bool = False,
) -> Tuple[Optional[float], Optional[str]]:
    """
    Extract probability of "Yes" using logits instead of generation.
    
    Returns:
        Tuple of (p_yes, error_message)
        - p_yes in [0, 1] if successful, None if failed
        - error_message is None if successful, describes failure otherwise
    """
    try:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img1},
                    {"type": "image", "image": img2},
                    {"type": "text", "text": prompt},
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

        model_dtype = next(model.parameters()).dtype
        for key in inputs:
            if inputs[key].dtype == torch.float32:
                inputs[key] = inputs[key].to(model_dtype)

        autocast_enabled = device.startswith("cuda")
        autocast_dtype = model_dtype if model_dtype in (torch.float16, torch.bfloat16) else torch.float16

        if debug:
            print(f"    [DEBUG] Input shape: {inputs['input_ids'].shape}")
            print(f"    [DEBUG] Model dtype: {model_dtype}")
            print(f"    [DEBUG] Autocast enabled: {autocast_enabled}")
            print(f"    [DEBUG] Autocast dtype: {autocast_dtype}")
            for key in inputs:
                print(f"    [DEBUG] {key} dtype: {inputs[key].dtype}")

        with torch.inference_mode():
            if autocast_enabled:
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    outputs = model(**inputs)
            else:
                outputs = model(**inputs)
            logits = outputs.logits  # [batch, seq_len, vocab_size]

        if debug:
            print(f"    [DEBUG] Logits shape: {logits.shape}")

        # Get logits at the last position (where first token would be generated)
        last_logits = logits[0, -1, :].float()  # Cast to float32 for stable softmax

        if debug:
            print(f"    [DEBUG] Last logits shape: {last_logits.shape}")
            print(f"    [DEBUG] Yes token IDs: {yes_token_ids}")
            print(f"    [DEBUG] No token IDs: {no_token_ids}")
            print(f"    [DEBUG] Yes logits: {last_logits[yes_token_ids].tolist()}")
            print(f"    [DEBUG] No logits: {last_logits[no_token_ids].tolist()}")

        # Sum logits for all Yes/No token variations
        yes_logit = torch.logsumexp(last_logits[yes_token_ids], dim=0)
        no_logit = torch.logsumexp(last_logits[no_token_ids], dim=0)

        if debug:
            print(f"    [DEBUG] Combined yes_logit: {yes_logit.item():.4f}")
            print(f"    [DEBUG] Combined no_logit: {no_logit.item():.4f}")

        # Compute softmax probability
        probs = F.softmax(torch.stack([yes_logit, no_logit]), dim=0)
        p_yes = probs[0].item()

        if debug:
            print(f"    [DEBUG] p_yes: {p_yes:.4f}, p_no: {probs[1].item():.4f}")

        return p_yes, None

    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        return None, error_msg


def hard_decode_pairwise(
    model,
    tokenizer,
    img1: Image.Image,
    img2: Image.Image,
    prompt: str,
    device: str,
    max_new_tokens: int,
) -> Tuple[str, str]:
    """Fallback: Hard Yes/No decoding via generation."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": img1},
                {"type": "image", "image": img2},
                {"type": "text", "text": prompt},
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
            max_new_tokens=max_new_tokens,
            use_cache=True,
            do_sample=False,
        )

    prompt_len = inputs["input_ids"].shape[1]
    completion_ids = outputs[:, prompt_len:]
    completion_text = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)[0]

    # Parse Yes/No
    s = completion_text.strip().lower()
    m = re.search(r"\b(yes|no|0|1)\b", s)
    if m:
        tok = m.group(1)
        if tok in ["yes", "1"]:
            return "1", completion_text
        else:
            return "0", completion_text
    return "0", completion_text  # Default to "0"


def compute_sample_metrics(pred: str, gt: str) -> Dict[str, float]:
    """Compute metrics for a single sample."""
    if pred is None or len(pred) != 8:
        return {
            "digit_accuracy": 0.0,
            "exact_match": 0.0,
            "grouping_correct": 0.0,
            "parse_error": 1.0,
        }

    correct = sum(p == g for p, g in zip(pred, gt))
    digit_accuracy = correct / 8.0
    exact_match = 1.0 if pred == gt else 0.0
    gt_flipped = ''.join('1' if c == '0' else '0' for c in gt)
    grouping_correct = 1.0 if (pred == gt or pred == gt_flipped) else 0.0

    return {
        "digit_accuracy": digit_accuracy,
        "exact_match": exact_match,
        "grouping_correct": grouping_correct,
        "parse_error": 0.0,
    }


def main() -> None:
    args = parse_args()

    from unsloth import FastVisionModel
    from peft import PeftModel

    root_dir = Path(args.root_dir)

    # Load samples
    print(f"Loading eval samples from {args.eval_samples}...")
    samples = load_samples(
        Path(args.eval_samples), root_dir, args.drop_path_parts,
        args.force_root_join, args.max_samples, args.shuffle, args.seed
    )
    print(f"Loaded {len(samples)} samples")

    # Load model
    print(f"Loading model: {args.base_model_name}...")
    model, tokenizer = FastVisionModel.from_pretrained(
        args.base_model_name,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
    )

    if args.lora_dir:
        print(f"Loading LoRA adapters from {args.lora_dir}...")
        model = PeftModel.from_pretrained(model, args.lora_dir)
        model_type = "pairwise-soft-finetuned"
    else:
        print("No LoRA adapters; using base model.")
        model_type = "pairwise-soft-base"

    FastVisionModel.for_inference(model)
    model.eval()

    device = "cuda"

    # Get Yes/No token IDs
    yes_token_ids, no_token_ids = get_yes_no_token_ids(tokenizer)
    print(f"Yes token IDs: {yes_token_ids}")
    print(f"No token IDs: {no_token_ids}")

    if not yes_token_ids or not no_token_ids:
        print("WARNING: Could not find Yes/No tokens. Will rely on fallback.")

    # Run evaluation
    all_predictions = []
    all_metrics = defaultdict(list)
    soft_success = 0
    hard_fallback = 0
    extraction_errors = []

    for idx, sample in enumerate(tqdm(samples, desc="Evaluating (soft pairwise)"), start=1):
        images = [load_image_pil(p) for p in sample["_resolved_paths"]]
        anchor_img = images[0]

        # Enable debug for first N samples
        sample_debug = args.debug and idx <= args.debug_samples

        if sample_debug:
            print(f"\n{'='*60}")
            print(f"SAMPLE {idx} - Detailed Debug")
            print(f"{'='*60}")
            print(f"GT labels: {sample['labels']}")
            print(f"Crop paths: {sample['crops'][:2]}...")

        # Get soft scores for crops 2-8 (7 comparisons)
        p_yes_scores = []
        fallback_used = []
        errors_this_sample = []

        for i in range(1, 8):
            if sample_debug:
                print(f"\n  Comparing anchor (crop 0) vs crop {i}:")

            # Try soft extraction first
            p_yes = None
            error_msg = None
            if yes_token_ids and no_token_ids:
                p_yes, error_msg = extract_yes_no_probability(
                    model, tokenizer, anchor_img, images[i],
                    args.prompt, device, yes_token_ids, no_token_ids,
                    debug=sample_debug
                )

            if p_yes is not None:
                p_yes_scores.append(p_yes)
                fallback_used.append(False)
                soft_success += 1
                if sample_debug:
                    print(f"    -> Soft extraction SUCCESS: p_yes = {p_yes:.4f}")
            else:
                if error_msg:
                    errors_this_sample.append(f"crop_{i}: {error_msg}")
                    if sample_debug:
                        print(f"    -> Soft extraction FAILED: {error_msg}")
                
                if args.fallback_to_hard:
                    # Fallback to hard decoding
                    hard_pred, raw_output = hard_decode_pairwise(
                        model, tokenizer, anchor_img, images[i],
                        args.prompt, device, args.max_new_tokens
                    )
                    # Convert hard prediction to pseudo-probability
                    p_yes_scores.append(1.0 if hard_pred == "1" else 0.0)
                    fallback_used.append(True)
                    hard_fallback += 1
                    if sample_debug:
                        print(f"    -> Hard fallback: pred={hard_pred}, raw='{raw_output[:50]}...'")
                else:
                    # No fallback, default to 0
                    p_yes_scores.append(0.0)
                    fallback_used.append(True)
                    if sample_debug:
                        print(f"    -> No fallback, defaulting to 0.0")

        if errors_this_sample:
            extraction_errors.append({"sample": idx, "errors": errors_this_sample})

        # Top-K selection: anchor is "1", select top-k most similar
        if args.threshold is not None:
            pairwise_preds = ["1" if p > args.threshold else "0" for p in p_yes_scores]
            if sample_debug:
                print(f"\n  Using threshold {args.threshold}")
        else:
            # Top-K selection (default: k=3, so anchor + 3 = 4 in group)
            k = args.top_k
            sorted_indices = np.argsort(p_yes_scores)[::-1]  # Descending
            top_k_indices = set(sorted_indices[:k])
            pairwise_preds = ["1" if i in top_k_indices else "0" for i in range(7)]
            if sample_debug:
                print(f"\n  Using top-{k} selection")
                print(f"  Sorted indices (desc by p_yes): {sorted_indices.tolist()}")
                print(f"  Top-{k} indices: {top_k_indices}")

        # Aggregate: anchor "1" + 7 predictions
        pred_str = "1" + "".join(pairwise_preds)
        gt_str = sample["labels"]

        if idx <= args.debug_samples:
            print(f"\n--- Sample {idx} Summary ---")
            print(f"  GT:        {gt_str}")
            print(f"  Pred:      {pred_str}")
            print(f"  p_yes:     {[f'{p:.3f}' for p in p_yes_scores]}")
            print(f"  Fallback:  {fallback_used}")
            match = "CORRECT" if pred_str == gt_str or pred_str == ''.join('1' if c == '0' else '0' for c in gt_str) else "WRONG"
            print(f"  Result:    {match}")

        metrics = compute_sample_metrics(pred_str, gt_str)

        pred_data = {
            "idx": idx - 1,
            "pred": pred_str,
            "pred_raw": f"Soft scores: {[round(p, 3) for p in p_yes_scores]}",
            "gt": gt_str,
            "gid_a": sample["gid_a"],
            "gid_b": sample["gid_b"],
            "crops": sample["crops"],
            "scene_a": sample.get("scene_a"),
            "scene_b": sample.get("scene_b"),
            "p_yes_scores": [round(p, 4) for p in p_yes_scores],
            "pairwise_predictions": pairwise_preds,
            **metrics,
        }
        all_predictions.append(pred_data)

        for k, v in metrics.items():
            all_metrics[k].append(v)

        if args.log_every and idx % args.log_every == 0:
            acc = np.mean(all_metrics["digit_accuracy"])
            grp = np.mean(all_metrics["grouping_correct"])
            print(f"[{idx}/{len(samples)}] Digit Acc: {acc:.3f}, Grouping: {grp:.3f}")

    # Aggregate metrics
    agg_metrics = {k: float(np.mean(v)) for k, v in all_metrics.items()}

    # Print results
    print("\n" + "="*60)
    print(f"EVALUATION RESULTS ({model_type.upper()})")
    print("="*60)

    method_str = f"top-{args.top_k} selection" if args.threshold is None else f"threshold {args.threshold}"
    print(f"\nMethod: Soft pairwise with {method_str}")
    print(f"Samples: {len(all_predictions)}")
    print(f"Total pairwise comparisons: {len(all_predictions) * 7}")
    print(f"Soft extractions succeeded: {soft_success}")
    print(f"Hard fallbacks used: {hard_fallback}")
    
    if extraction_errors:
        print(f"\nExtraction errors occurred in {len(extraction_errors)} samples:")
        for err in extraction_errors[:5]:  # Show first 5
            print(f"  Sample {err['sample']}: {err['errors'][:2]}...")  # First 2 errors
        if len(extraction_errors) > 5:
            print(f"  ... and {len(extraction_errors) - 5} more samples with errors")

    print("\nPer-Sample Metrics:")
    print(f"  Digit Accuracy:     {agg_metrics['digit_accuracy']*100:.1f}%")
    print(f"  Exact Match:        {agg_metrics['exact_match']*100:.1f}%")
    print(f"  Grouping Correct:   {agg_metrics['grouping_correct']*100:.1f}%")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = {
        "model_type": model_type,
        "method": f"soft_pairwise_top{args.top_k}" if args.threshold is None else f"soft_pairwise_threshold{args.threshold}",
        "base_model": args.base_model_name,
        "lora_dir": args.lora_dir,
        "eval_samples": args.eval_samples,
        "num_samples": len(all_predictions),
        "total_pairwise_comparisons": len(all_predictions) * 7,
        "soft_success": soft_success,
        "hard_fallback": hard_fallback,
        "extraction_errors_count": len(extraction_errors),
        "extraction_errors": extraction_errors[:10],  # Save first 10 for debugging
        "top_k": args.top_k,
        "threshold": args.threshold,
        "metrics": agg_metrics,
        "predictions": all_predictions,
    }

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nPredictions saved to {output_path}")
    print("\nCompatible with: eval_3D_masks.py")


if __name__ == "__main__":
    main()
