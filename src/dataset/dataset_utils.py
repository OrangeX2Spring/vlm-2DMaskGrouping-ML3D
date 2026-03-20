import numpy as np
import cv2
from typing import List, Tuple

def crop_rgb(rgb, bbox):
    x, y, w, h = bbox
    return rgb[y:y+h, x:x+w]

def crop_mask(mask, bbox):
    x, y, w, h = bbox
    return mask[y:y+h, x:x+w]

def apply_binary_mask(rgb_crop, mask_crop, inst_id, bg=0):
    m = (mask_crop == inst_id)
    out = rgb_crop.copy()
    out[~m] = bg
    return out

def pad_to_square(img, pad_value=0):
    h, w = img.shape[:2]
    if h == w:
        return img
    size = max(h, w)
    out = np.full((size, size, *img.shape[2:]), pad_value, dtype=img.dtype)
    y0 = (size - h) // 2
    x0 = (size - w) // 2
    out[y0:y0+h, x0:x0+w] = img
    return out

def resize(img, size=224):
    """
    Resize image using appropriate interpolation method.
    - INTER_AREA for downscaling (better quality, reduces aliasing)
    - INTER_LANCZOS4 for upscaling (sharper results, less blur)
    """
    h, w = img.shape[:2]
    current_size = max(h, w)
    
    if current_size > size:
        # Downscaling: use INTER_AREA (best for shrinking)
        interpolation = cv2.INTER_AREA
    else:
        # Upscaling: use INTER_LANCZOS4 (sharper than INTER_LINEAR/INTER_CUBIC)
        interpolation = cv2.INTER_LANCZOS4
    
    return cv2.resize(img, (size, size), interpolation=interpolation)

def is_low_quality_crop(
    img: np.ndarray,
    std_thresh: float = 5.0,
    low_mean: float = 15.0,
    high_mean: float = 240.0,
) -> bool:
    """Detect near-uniform dark/bright crops that are likely garbage."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mean = float(gray.mean())
    std = float(gray.std())
    return std < std_thresh and (mean <= low_mean or mean >= high_mean)

def keep_instance(area: int, bbox: List[int], min_area=200, min_wh=8, 
                  target_size=224, max_upscale_ratio=8.0, min_fill_ratio=0.15) -> bool:
    """
    Filter instances based on quality criteria.
    
    Args:
        area: Mask area in pixels
        bbox: Bounding box [x, y, w, h]
        min_area: Minimum mask area (default: 200)
        min_wh: Minimum width/height (default: 8)
        target_size: Target crop size for resizing (default: 224)
        max_upscale_ratio: Maximum allowed upscale ratio to avoid blurry crops (default: 8.0)
                          e.g., 8.0 means min input size of 28x28 for 224 target
        min_fill_ratio: Minimum ratio of mask area to bbox area (default: 0.15)
                        Crops below this will be mostly black background
    
    Returns:
        True if instance should be kept, False otherwise
    """
    x, y, w, h = bbox
    if area < min_area:
        return False
    if w < min_wh or h < min_wh:
        return False
    
    # Calculate upscale ratio - reject crops that would be upscaled too much
    current_size = max(w, h)
    upscale_ratio = target_size / current_size
    if upscale_ratio > max_upscale_ratio:
        return False
    
    # Reject crops with too much black background (low fill ratio)
    bbox_area = w * h
    if bbox_area > 0:
        fill_ratio = area / bbox_area
        if fill_ratio < min_fill_ratio:
            return False
    
    return True

def compute_quality_score(bbox: List[int], area: int, target_size: int = 224) -> Tuple[float, float]:
    """
    Compute quality metrics for a crop.
    
    Returns:
        upscale_ratio: How much the crop needs to be enlarged (1.0 = no scaling, >1 = upscaling)
        fill_ratio: How much of the bbox is filled by the mask (higher = better segmentation)
    """
    x, y, w, h = bbox
    current_size = max(w, h)
    upscale_ratio = target_size / current_size
    fill_ratio = area / (w * h) if w * h > 0 else 0
    return upscale_ratio, fill_ratio

def fix_bbox_xywh(bbox):
    x, y, w, h = bbox
    if w == 0: w = 1
    if h == 0: h = 1
    return [x, y, w, h]