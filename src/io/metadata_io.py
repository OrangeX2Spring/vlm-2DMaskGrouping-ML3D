import json
from pathlib import Path
from typing import Union

def load_scene_metadata(scene_meta_path: Union[str, Path]) -> dict:
    with open(scene_meta_path, "r") as f:
        return json.load(f)

def iter_views(scene_meta: dict):
    for v in scene_meta.get("views", []):
        yield v