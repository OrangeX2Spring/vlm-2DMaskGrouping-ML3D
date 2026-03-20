"""
Check and Report Crop Quality

This script analyzes the quality of generated crops for the mask grouping task.
It reports on:
- Image statistics (mean, std, pixel distributions)
- Quality metrics (upscale ratio, fill ratio, non-black pixels)
- Potential issues (too dark, too bright, low contrast, excessive upscaling)

"""

import argparse
import json
import sys
from collections import defaultdict

from src.io.io_utils import load_jsonl
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm


# Quality thresholds 
DEFAULT_THRESHOLDS = {
    "min_std": 5.0,           # Minimum grayscale std (rejects uniform images)
    "min_mean": 15.0,         # Below this + low std = too dark
    "max_mean": 240.0,        # Above this + low std = too bright
    "max_upscale_ratio": 8.0, # Maximum acceptable upscale ratio
    "min_fill_ratio": 0.15,   # Minimum mask fill ratio in bbox
    "min_nonblack_ratio": 0.10,  # Minimum ratio of non-black pixels
    "expected_size": 224,     # Expected crop size
}


@dataclass
class ImageStats:
    """Statistics for a single crop image."""
    path: str
    exists: bool = True
    width: int = 0
    height: int = 0
    channels: int = 0

    # Pixel statistics (on grayscale)
    gray_mean: float = 0.0
    gray_std: float = 0.0
    gray_min: int = 0
    gray_max: int = 0

    # Color channel statistics
    r_mean: float = 0.0
    g_mean: float = 0.0
    b_mean: float = 0.0

    # Quality indicators
    nonblack_pixel_count: int = 0
    nonblack_ratio: float = 0.0

    # Quality flags
    is_too_dark: bool = False
    is_too_bright: bool = False
    is_low_contrast: bool = False
    is_wrong_size: bool = False
    is_mostly_black: bool = False

    # From manifest (if available)
    upscale_ratio: Optional[float] = None
    fill_ratio: Optional[float] = None
    area: Optional[int] = None
    scene: Optional[str] = None
    instance_id: Optional[int] = None


@dataclass
class QualityReport:
    """Aggregated quality report for all crops."""
    total_crops: int = 0
    valid_crops: int = 0
    missing_crops: int = 0

    # Issue counts
    too_dark: int = 0
    too_bright: int = 0
    low_contrast: int = 0
    wrong_size: int = 0
    mostly_black: int = 0
    high_upscale: int = 0
    low_fill: int = 0

    # Statistics distributions
    gray_mean_distribution: Dict[str, int] = field(default_factory=dict)
    gray_std_distribution: Dict[str, int] = field(default_factory=dict)
    size_distribution: Dict[str, int] = field(default_factory=dict)
    upscale_distribution: Dict[str, int] = field(default_factory=dict)
    fill_distribution: Dict[str, int] = field(default_factory=dict)

    # Per-scene breakdown
    per_scene: Dict[str, Dict[str, int]] = field(default_factory=dict)

    # Per-split breakdown
    per_split: Dict[str, Dict[str, int]] = field(default_factory=dict)

    # Problematic crops (paths)
    problematic_crops: List[Dict[str, Any]] = field(default_factory=list)


def analyze_image(path: Path, thresholds: dict) -> ImageStats:
    """Analyze a single crop image and compute quality statistics."""
    stats = ImageStats(path=str(path))

    if not path.exists():
        stats.exists = False
        return stats

    img = cv2.imread(str(path))
    if img is None:
        stats.exists = False
        return stats

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    stats.height, stats.width = img.shape[:2]
    stats.channels = img.shape[2] if len(img.shape) > 2 else 1

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    stats.gray_mean = float(gray.mean())
    stats.gray_std = float(gray.std())
    stats.gray_min = int(gray.min())
    stats.gray_max = int(gray.max())

    stats.r_mean = float(img[:, :, 0].mean())
    stats.g_mean = float(img[:, :, 1].mean())
    stats.b_mean = float(img[:, :, 2].mean())

    nonblack_mask = np.any(img > 0, axis=2)
    stats.nonblack_pixel_count = int(nonblack_mask.sum())
    total_pixels = stats.width * stats.height
    stats.nonblack_ratio = stats.nonblack_pixel_count / total_pixels if total_pixels > 0 else 0

    stats.is_low_contrast = stats.gray_std < thresholds["min_std"]
    stats.is_too_dark = stats.is_low_contrast and stats.gray_mean <= thresholds["min_mean"]
    stats.is_too_bright = stats.is_low_contrast and stats.gray_mean >= thresholds["max_mean"]
    stats.is_wrong_size = (stats.width != thresholds["expected_size"] or
                           stats.height != thresholds["expected_size"])
    stats.is_mostly_black = stats.nonblack_ratio < thresholds["min_nonblack_ratio"]

    return stats


def load_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Load manifest JSONL file."""
    return load_jsonl(manifest_path)


def find_crops_in_directory(crops_dir: Path) -> List[Path]:
    """Find all PNG files in a crops directory."""
    return list(crops_dir.rglob("*.png"))


def categorize_value(value: float, bins: List[Tuple[float, float, str]]) -> str:
    """Categorize a value into bins."""
    for low, high, label in bins:
        if low <= value < high:
            return label
    return bins[-1][2] 


def generate_report(
    image_stats: List[ImageStats],
    thresholds: dict,
    max_problems: int = 100,
) -> QualityReport:
    """Generate aggregated quality report from image statistics."""
    report = QualityReport()
    report.total_crops = len(image_stats)

    # Initialize distributions
    mean_bins = [
        (0, 30, "very_dark"),
        (30, 80, "dark"),
        (80, 150, "medium"),
        (150, 200, "bright"),
        (200, 256, "very_bright"),
    ]
    std_bins = [
        (0, 5, "very_low"),
        (5, 20, "low"),
        (20, 50, "medium"),
        (50, 80, "high"),
        (80, 256, "very_high"),
    ]
    upscale_bins = [
        (0, 1, "downscale"),
        (1, 2, "1x-2x"),
        (2, 4, "2x-4x"),
        (4, 8, "4x-8x"),
        (8, float("inf"), "8x+"),
    ]
    fill_bins = [
        (0, 0.15, "very_low"),
        (0.15, 0.3, "low"),
        (0.3, 0.5, "medium"),
        (0.5, 0.7, "high"),
        (0.7, 1.01, "very_high"),
    ]

    for bins_dict in [report.gray_mean_distribution, report.gray_std_distribution,
                      report.size_distribution, report.upscale_distribution,
                      report.fill_distribution]:
        bins_dict.clear()

    for stats in image_stats:
        if not stats.exists:
            report.missing_crops += 1
            continue

        report.valid_crops += 1

        if stats.is_too_dark:
            report.too_dark += 1
        if stats.is_too_bright:
            report.too_bright += 1
        if stats.is_low_contrast:
            report.low_contrast += 1
        if stats.is_wrong_size:
            report.wrong_size += 1
        if stats.is_mostly_black:
            report.mostly_black += 1

        mean_cat = categorize_value(stats.gray_mean, mean_bins)
        report.gray_mean_distribution[mean_cat] = report.gray_mean_distribution.get(mean_cat, 0) + 1

        std_cat = categorize_value(stats.gray_std, std_bins)
        report.gray_std_distribution[std_cat] = report.gray_std_distribution.get(std_cat, 0) + 1

        size_key = f"{stats.width}x{stats.height}"
        report.size_distribution[size_key] = report.size_distribution.get(size_key, 0) + 1

        if stats.upscale_ratio is not None:
            upscale_cat = categorize_value(stats.upscale_ratio, upscale_bins)
            report.upscale_distribution[upscale_cat] = report.upscale_distribution.get(upscale_cat, 0) + 1
            if stats.upscale_ratio > thresholds["max_upscale_ratio"]:
                report.high_upscale += 1

        if stats.fill_ratio is not None:
            fill_cat = categorize_value(stats.fill_ratio, fill_bins)
            report.fill_distribution[fill_cat] = report.fill_distribution.get(fill_cat, 0) + 1
            if stats.fill_ratio < thresholds["min_fill_ratio"]:
                report.low_fill += 1

        # Per-scene breakdown
        if stats.scene:
            if stats.scene not in report.per_scene:
                report.per_scene[stats.scene] = {"total": 0, "issues": 0}
            report.per_scene[stats.scene]["total"] += 1
            if any([stats.is_too_dark, stats.is_too_bright, stats.is_low_contrast,
                   stats.is_mostly_black, stats.is_wrong_size]):
                report.per_scene[stats.scene]["issues"] += 1

        is_problematic = any([
            stats.is_too_dark,
            stats.is_too_bright,
            stats.is_low_contrast and not stats.is_too_dark and not stats.is_too_bright,
            stats.is_wrong_size,
            stats.is_mostly_black,
        ])

        if is_problematic and len(report.problematic_crops) < max_problems:
            issues = []
            if stats.is_too_dark:
                issues.append("too_dark")
            if stats.is_too_bright:
                issues.append("too_bright")
            if stats.is_low_contrast and not stats.is_too_dark and not stats.is_too_bright:
                issues.append("low_contrast")
            if stats.is_wrong_size:
                issues.append("wrong_size")
            if stats.is_mostly_black:
                issues.append("mostly_black")

            report.problematic_crops.append({
                "path": stats.path,
                "issues": issues,
                "gray_mean": round(stats.gray_mean, 2),
                "gray_std": round(stats.gray_std, 2),
                "nonblack_ratio": round(stats.nonblack_ratio, 3),
                "size": f"{stats.width}x{stats.height}",
                "scene": stats.scene,
            })

    return report


def print_report(report: QualityReport, thresholds: dict) -> None:
    """Print a formatted quality report to stdout."""
    print("\n" + "=" * 70)
    print("                    CROP QUALITY REPORT")
    print("=" * 70)

    # Summary
    print("\n--- SUMMARY ---")
    print(f"Total crops analyzed:  {report.total_crops}")
    print(f"Valid crops:           {report.valid_crops}")
    print(f"Missing/unreadable:    {report.missing_crops}")

    if report.valid_crops > 0:
        # Issue summary
        print("\n--- QUALITY ISSUES ---")
        print(f"Too dark (mean<{thresholds['min_mean']}, std<{thresholds['min_std']}):     {report.too_dark} ({100*report.too_dark/report.valid_crops:.1f}%)")
        print(f"Too bright (mean>{thresholds['max_mean']}, std<{thresholds['min_std']}):   {report.too_bright} ({100*report.too_bright/report.valid_crops:.1f}%)")
        print(f"Low contrast (std<{thresholds['min_std']}):                 {report.low_contrast} ({100*report.low_contrast/report.valid_crops:.1f}%)")
        print(f"Wrong size (not {thresholds['expected_size']}x{thresholds['expected_size']}):              {report.wrong_size} ({100*report.wrong_size/report.valid_crops:.1f}%)")
        print(f"Mostly black (<{100*thresholds['min_nonblack_ratio']:.0f}% non-black):        {report.mostly_black} ({100*report.mostly_black/report.valid_crops:.1f}%)")

        if report.high_upscale > 0 or report.low_fill > 0:
            print(f"High upscale (>{thresholds['max_upscale_ratio']}x):                {report.high_upscale} ({100*report.high_upscale/report.valid_crops:.1f}%)")
            print(f"Low fill ratio (<{thresholds['min_fill_ratio']}):              {report.low_fill} ({100*report.low_fill/report.valid_crops:.1f}%)")

        print("\n--- BRIGHTNESS DISTRIBUTION ---")
        for cat in ["very_dark", "dark", "medium", "bright", "very_bright"]:
            count = report.gray_mean_distribution.get(cat, 0)
            bar = "#" * (count * 40 // report.valid_crops) if report.valid_crops > 0 else ""
            print(f"  {cat:12}: {count:5} ({100*count/report.valid_crops:5.1f}%) {bar}")

        print("\n--- CONTRAST DISTRIBUTION ---")
        for cat in ["very_low", "low", "medium", "high", "very_high"]:
            count = report.gray_std_distribution.get(cat, 0)
            bar = "#" * (count * 40 // report.valid_crops) if report.valid_crops > 0 else ""
            print(f"  {cat:12}: {count:5} ({100*count/report.valid_crops:5.1f}%) {bar}")

        print("\n--- SIZE DISTRIBUTION ---")
        for size, count in sorted(report.size_distribution.items()):
            print(f"  {size:12}: {count:5} ({100*count/report.valid_crops:5.1f}%)")

        if report.upscale_distribution:
            print("\n--- UPSCALE RATIO DISTRIBUTION ---")
            for cat in ["downscale", "1x-2x", "2x-4x", "4x-8x", "8x+"]:
                count = report.upscale_distribution.get(cat, 0)
                bar = "#" * (count * 40 // report.valid_crops) if report.valid_crops > 0 else ""
                print(f"  {cat:12}: {count:5} ({100*count/report.valid_crops:5.1f}%) {bar}")

        if report.fill_distribution:
            print("\n--- FILL RATIO DISTRIBUTION ---")
            for cat in ["very_low", "low", "medium", "high", "very_high"]:
                count = report.fill_distribution.get(cat, 0)
                bar = "#" * (count * 40 // report.valid_crops) if report.valid_crops > 0 else ""
                print(f"  {cat:12}: {count:5} ({100*count/report.valid_crops:5.1f}%) {bar}")

        # Per-scene breakdown
        if report.per_scene:
            print("\n--- PER-SCENE BREAKDOWN ---")
            for scene, data in sorted(report.per_scene.items()):
                issue_pct = 100 * data["issues"] / data["total"] if data["total"] > 0 else 0
                print(f"  {scene:15}: {data['total']:5} crops, {data['issues']:5} issues ({issue_pct:.1f}%)")

        # Problematic crops
        if report.problematic_crops:
            print(f"\n--- SAMPLE PROBLEMATIC CROPS (showing {len(report.problematic_crops)}) ---")
            for i, crop in enumerate(report.problematic_crops[:10]):
                print(f"\n  [{i+1}] {crop['path']}")
                print(f"      Issues: {', '.join(crop['issues'])}")
                print(f"      Stats: mean={crop['gray_mean']}, std={crop['gray_std']}, nonblack={crop['nonblack_ratio']:.1%}")

    # Overall quality assessment
    print("\n" + "=" * 70)
    if report.valid_crops == 0:
        print("RESULT: No valid crops found!")
    else:
        issue_rate = (report.too_dark + report.too_bright + report.mostly_black + report.wrong_size) / report.valid_crops
        if issue_rate < 0.01:
            print("RESULT: EXCELLENT - Less than 1% of crops have quality issues")
        elif issue_rate < 0.05:
            print("RESULT: GOOD - Less than 5% of crops have quality issues")
        elif issue_rate < 0.10:
            print("RESULT: FAIR - 5-10% of crops have quality issues")
        else:
            print(f"RESULT: NEEDS ATTENTION - {100*issue_rate:.1f}% of crops have quality issues")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Check and report crop quality",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Input sources
    parser.add_argument("--manifest", type=str, default=None,
                        help="Path to manifest.jsonl file with crop metadata")
    parser.add_argument("--crops-dir", type=str, default=None,
                        help="Path to crops directory to scan for PNG files")
    parser.add_argument("--root-dir", type=str, default=".",
                        help="Root directory for resolving relative paths")

    # Output options
    parser.add_argument("--output-report", type=str, default=None,
                        help="Save detailed report to JSON file")
    parser.add_argument("--show-problems", type=int, default=100,
                        help="Maximum number of problematic crops to collect (default: 100)")
    parser.add_argument("--quiet", action="store_true",
                        help="Only print summary, no detailed output")

    # Quality thresholds
    parser.add_argument("--min-std", type=float, default=DEFAULT_THRESHOLDS["min_std"],
                        help=f"Minimum grayscale std (default: {DEFAULT_THRESHOLDS['min_std']})")
    parser.add_argument("--min-mean", type=float, default=DEFAULT_THRESHOLDS["min_mean"],
                        help=f"Dark threshold mean (default: {DEFAULT_THRESHOLDS['min_mean']})")
    parser.add_argument("--max-mean", type=float, default=DEFAULT_THRESHOLDS["max_mean"],
                        help=f"Bright threshold mean (default: {DEFAULT_THRESHOLDS['max_mean']})")
    parser.add_argument("--max-upscale", type=float, default=DEFAULT_THRESHOLDS["max_upscale_ratio"],
                        help=f"Max upscale ratio (default: {DEFAULT_THRESHOLDS['max_upscale_ratio']})")
    parser.add_argument("--min-fill", type=float, default=DEFAULT_THRESHOLDS["min_fill_ratio"],
                        help=f"Min fill ratio (default: {DEFAULT_THRESHOLDS['min_fill_ratio']})")
    parser.add_argument("--min-nonblack", type=float, default=DEFAULT_THRESHOLDS["min_nonblack_ratio"],
                        help=f"Min non-black pixel ratio (default: {DEFAULT_THRESHOLDS['min_nonblack_ratio']})")
    parser.add_argument("--expected-size", type=int, default=DEFAULT_THRESHOLDS["expected_size"],
                        help=f"Expected crop size (default: {DEFAULT_THRESHOLDS['expected_size']})")

    args = parser.parse_args()

    # Validate inputs
    if args.manifest is None and args.crops_dir is None:
        default_manifests = [
            Path("outputs/m2/manifest.jsonl"),
            Path("outputs/m2_sam/manifest.jsonl"),
        ]
        default_crops = [
            Path("outputs/m2/crops"),
            Path("outputs/m2_sam/crops"),
        ]

        for m in default_manifests:
            if m.exists():
                args.manifest = str(m)
                print(f"Found manifest: {m}")
                break

        for c in default_crops:
            if c.exists():
                args.crops_dir = str(c)
                print(f"Found crops directory: {c}")
                break

        if args.manifest is None and args.crops_dir is None:
            print("Error: No manifest or crops directory specified and no defaults found.")
            print("Run crop generation first:")
            print("  python -m src.dataset.make_crops")
            sys.exit(1)

    thresholds = {
        "min_std": args.min_std,
        "min_mean": args.min_mean,
        "max_mean": args.max_mean,
        "max_upscale_ratio": args.max_upscale,
        "min_fill_ratio": args.min_fill,
        "min_nonblack_ratio": args.min_nonblack,
        "expected_size": args.expected_size,
    }

    root_dir = Path(args.root_dir)

    # Collect crop paths and metadata
    crop_data: Dict[str, Dict[str, Any]] = {}  # path -> metadata

    # Load from manifest if provided
    if args.manifest:
        manifest_path = Path(args.manifest)
        if manifest_path.exists():
            print(f"Loading manifest: {manifest_path}")
            entries = load_manifest(manifest_path)
            print(f"Found {len(entries)} entries in manifest")

            for entry in entries:
                crop_path = entry.get("crop_path", "")
                crop_data[crop_path] = entry
        else:
            print(f"Warning: Manifest not found: {manifest_path}")

    # Scan crops directory if provided
    if args.crops_dir:
        crops_dir = Path(args.crops_dir)
        if crops_dir.exists():
            print(f"Scanning crops directory: {crops_dir}")
            png_files = find_crops_in_directory(crops_dir)
            print(f"Found {len(png_files)} PNG files")

            for png_path in png_files:
                rel_path = str(png_path.relative_to(root_dir)) if png_path.is_relative_to(root_dir) else str(png_path)
                if rel_path not in crop_data:
                    crop_data[rel_path] = {"crop_path": rel_path}
        else:
            print(f"Warning: Crops directory not found: {crops_dir}")

    if not crop_data:
        print("No crops found to analyze.")
        sys.exit(1)

    print(f"\nAnalyzing {len(crop_data)} crops...")

    image_stats: List[ImageStats] = []

    for rel_path, metadata in tqdm(crop_data.items(), desc="Analyzing crops", disable=args.quiet):
        full_path = root_dir / rel_path

        # Analyze image
        stats = analyze_image(full_path, thresholds)

        # Add metadata from manifest
        if "upscale_ratio" in metadata:
            stats.upscale_ratio = metadata["upscale_ratio"]
        if "fill_ratio" in metadata:
            stats.fill_ratio = metadata["fill_ratio"]
        if "area" in metadata:
            stats.area = metadata["area"]
        if "scene" in metadata:
            stats.scene = metadata["scene"]
        if "3d_instance_id" in metadata:
            stats.instance_id = metadata["3d_instance_id"]

        image_stats.append(stats)

    # Generate report
    report = generate_report(image_stats, thresholds, max_problems=args.show_problems)

    if not args.quiet:
        print_report(report, thresholds)
    else:
        print(f"\nTotal: {report.total_crops}, Valid: {report.valid_crops}, "
              f"Issues: {report.too_dark + report.too_bright + report.mostly_black}")

    # Save JSON report if requested
    if args.output_report:
        output_path = Path(args.output_report)
        report_dict = asdict(report)
        with open(output_path, "w") as f:
            json.dump(report_dict, f, indent=2)
        print(f"Saved detailed report to: {output_path}")

    if report.valid_crops == 0:
        sys.exit(1)

    issue_rate = (report.too_dark + report.too_bright + report.mostly_black) / report.valid_crops
    if issue_rate > 0.10:
        sys.exit(2) 

    sys.exit(0)


if __name__ == "__main__":
    main()
