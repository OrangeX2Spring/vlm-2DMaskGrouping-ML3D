import cv2
import numpy as np

def read_rgb(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def read_mask_uint16(path: str) -> np.ndarray:
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.dtype != np.uint16 and m.dtype != np.int32 and m.dtype != np.int64:
        # allow but warn by converting
        m = m.astype(np.int32)
    return m