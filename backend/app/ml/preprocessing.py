"""OpenCV image preprocessing & quality feature extraction for InspectAI."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(image_bgr: np.ndarray, size: int = 224) -> dict[str, np.ndarray | float]:
    """Normalize, denoise, and extract OpenCV visual statistics from a product image.

    Returns a dictionary with:
    - resized: BGR image resized to (size, size)
    - enhanced: CLAHE-normalized + bilateral-filtered BGR image
    - gray: Grayscale enhanced image
    - edges: Canny edge map
    - sharpness: Laplacian variance (focus quality)
    - contrast: Standard deviation of luminance
    """
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_AREA)

    # Bilateral filter preserves defect edges while smoothing sensor noise
    denoised = cv2.bilateralFilter(resized, d=5, sigmaColor=40, sigmaSpace=40)

    # CLAHE on L channel in LAB color space to handle factory lighting variations
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge([l_norm, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, threshold1=60, threshold2=160)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(np.std(l_norm))
    edge_density = float(np.mean(edges > 0))

    return {
        "resized": resized,
        "enhanced": enhanced,
        "gray": gray,
        "edges": edges,
        "sharpness": sharpness,
        "contrast": contrast,
        "edge_density": edge_density,
    }


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode uploaded image bytes into an OpenCV BGR ndarray."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unable to decode image file. Supported formats: PNG, JPG, BMP, WEBP.")
    return img
