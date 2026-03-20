"""Shared I/O utilities for JSONL, path resolution, and image loading."""

import json
from pathlib import Path
from typing import Any, Dict, List, Union


def load_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load a JSONL file into a list of dicts."""
    path = Path(path)
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_path(
    path: str,
    root_dir: Path,
    drop_parts: int = 0,
    force_root_join: bool = False,
) -> Path:
    """Resolve a path with optional part dropping and root joining.

    Args:
        path: Path string (may be absolute or relative)
        root_dir: Root directory for joining
        drop_parts: Drop N leading path parts before joining
        force_root_join: If True, always join with root_dir even for absolute paths

    Returns:
        Resolved Path
    """
    p = Path(path)
    if p.is_absolute() and not force_root_join and drop_parts <= 0:
        return p
    parts = p.parts
    if drop_parts > 0:
        parts = parts[drop_parts:]
    return root_dir / Path(*parts)


def load_image_pil(path: Union[str, Path]):
    """Load image as PIL Image (RGB). Used by VLM scripts."""
    from PIL import Image
    return Image.open(path).convert("RGB")
