"""Procedural industrial product & defect generator for InspectAI.

Generates realistic synthetic factory camera images for four product lines:
- metal_plate: Brushed machined metal plate with mounting holes
- bottle: Glass/PET bottle cap & neck inspection
- cable: Braided/insulated industrial cable harness
- electronic_part: PCB / IC package with solder pads

Supports GOOD samples and 4 defect categories:
- scratch: Linear/curved surface abrasions
- dent: Circular/elliptical shadow-rimmed indentations
- crack: Jagged structural fractures
- contamination: Oil/rust/residue blotches

Also returns pixel-level ground-truth masks for segmentation & AUROC evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

ProductType = Literal["metal_plate", "bottle", "cable", "electronic_part"]
DefectClass = Literal["good", "scratch", "dent", "crack", "contamination"]

PRODUCT_TYPES: list[ProductType] = ["metal_plate", "bottle", "cable", "electronic_part"]
DEFECT_CLASSES: list[DefectClass] = ["good", "scratch", "dent", "crack", "contamination"]


def _add_brushed_texture(img: np.ndarray, rng: np.random.Generator, strength: float = 12.0) -> np.ndarray:
    h, w = img.shape[:2]
    streaks = rng.normal(0, strength, (h, 1)).astype(np.float32)
    streaks = np.repeat(streaks, w, axis=1)
    noise = rng.normal(0, strength * 0.35, (h, w)).astype(np.float32)
    combined = (streaks + noise)[..., None]
    out = np.clip(img.astype(np.float32) + combined, 0, 255).astype(np.uint8)
    return out


def _add_lighting_gradient(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    cx = rng.uniform(0.25, 0.75) * w
    cy = rng.uniform(0.25, 0.75) * h
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_d = np.sqrt(w**2 + h**2)
    vignette = 1.12 - 0.32 * (dist / max_d)
    out = np.clip(img.astype(np.float32) * vignette[..., None], 0, 255).astype(np.uint8)
    return out


def _draw_base_product(product: ProductType, size: int, rng: np.random.Generator) -> np.ndarray:
    canvas = np.full((size, size, 3), (26, 30, 38), dtype=np.uint8)

    if product == "metal_plate":
        margin = int(size * 0.14)
        cv2.rectangle(canvas, (margin, margin), (size - margin, size - margin), (142, 150, 162), -1)
        cv2.rectangle(canvas, (margin, margin), (size - margin, size - margin), (188, 196, 208), 3)
        # Inner bevel
        b = margin + 12
        cv2.rectangle(canvas, (b, b), (size - b, size - b), (125, 133, 145), 2)
        # Four corner mounting holes
        offset = margin + 24
        for hx, hy in [(offset, offset), (size - offset, offset), (offset, size - offset), (size - offset, size - offset)]:
            cv2.circle(canvas, (hx, hy), 10, (32, 36, 44), -1)
            cv2.circle(canvas, (hx, hy), 10, (195, 202, 214), 2)
        canvas = _add_brushed_texture(canvas, rng, strength=10.0)

    elif product == "bottle":
        center = (size // 2, size // 2)
        # Outer bottle shoulder
        cv2.circle(canvas, center, int(size * 0.38), (62, 118, 148), -1)
        cv2.circle(canvas, center, int(size * 0.38), (110, 175, 205), 3)
        # Neck ring
        cv2.circle(canvas, center, int(size * 0.24), (88, 152, 184), -1)
        # Cap with ridges
        cv2.circle(canvas, center, int(size * 0.18), (205, 212, 220), -1)
        for angle in range(0, 360, 15):
            rad = np.deg2rad(angle)
            x1 = int(center[0] + np.cos(rad) * size * 0.14)
            y1 = int(center[1] + np.sin(rad) * size * 0.14)
            x2 = int(center[0] + np.cos(rad) * size * 0.18)
            y2 = int(center[1] + np.sin(rad) * size * 0.18)
            cv2.line(canvas, (x1, y1), (x2, y2), (140, 148, 158), 2)

    elif product == "cable":
        y_mid = size // 2
        half_h = int(size * 0.16)
        cv2.rectangle(canvas, (0, y_mid - half_h), (size, y_mid + half_h), (48, 56, 68), -1)
        cv2.line(canvas, (0, y_mid - half_h), (size, y_mid - half_h), (96, 108, 124), 2)
        cv2.line(canvas, (0, y_mid + half_h), (size, y_mid + half_h), (28, 32, 40), 2)
        # Copper/colored core bands
        for x in range(16, size, 28):
            cv2.line(canvas, (x, y_mid - half_h + 4), (x + 10, y_mid + half_h - 4), (72, 84, 100), 2)
        # Connector collar on left
        cv2.rectangle(canvas, (8, y_mid - half_h - 8), (44, y_mid + half_h + 8), (148, 156, 168), -1)

    elif product == "electronic_part":
        m = int(size * 0.12)
        # Green PCB substrate
        cv2.rectangle(canvas, (m, m), (size - m, size - m), (44, 98, 58), -1)
        cv2.rectangle(canvas, (m, m), (size - m, size - m), (80, 150, 96), 2)
        # Copper traces
        for t in range(m + 18, size - m - 14, 22):
            cv2.line(canvas, (m + 8, t), (size - m - 8, t), (178, 148, 86), 2)
        # Central IC chip
        ic = int(size * 0.30)
        cv2.rectangle(canvas, (ic, ic), (size - ic, size - ic), (34, 38, 44), -1)
        cv2.rectangle(canvas, (ic, ic), (size - ic, size - ic), (110, 118, 128), 2)
        # Solder pins
        for p in range(ic + 8, size - ic - 4, 12):
            cv2.rectangle(canvas, (ic - 8, p), (ic, p + 5), (205, 210, 216), -1)
            cv2.rectangle(canvas, (size - ic, p), (size - ic + 8, p + 5), (205, 210, 216), -1)

    return _add_lighting_gradient(canvas, rng)


def _apply_defect(
    img: np.ndarray,
    defect: DefectClass,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = img.shape[:2]
    out = img.copy()
    mask = np.zeros((h, w), dtype=np.uint8)

    if defect == "good":
        return out, mask

    # Keep defects within central product region
    cx = int(rng.uniform(0.28, 0.72) * w)
    cy = int(rng.uniform(0.28, 0.72) * h)

    if defect == "scratch":
        angle = rng.uniform(0, np.pi)
        length = rng.uniform(0.18, 0.34) * w
        dx = int(np.cos(angle) * length * 0.5)
        dy = int(np.sin(angle) * length * 0.5)
        p1 = (np.clip(cx - dx, 20, w - 20), np.clip(cy - dy, 20, h - 20))
        p2 = (np.clip(cx + dx, 20, w - 20), np.clip(cy + dy, 20, h - 20))
        # Bright metallic / dark gouge scratch
        cv2.line(out, p1, p2, (235, 240, 248), 2)
        cv2.line(out, (p1[0] + 1, p1[1] + 2), (p2[0] + 1, p2[1] + 2), (35, 38, 44), 2)
        cv2.line(mask, p1, p2, 255, 7)

    elif defect == "dent":
        rx = int(rng.uniform(12, 22))
        ry = int(rng.uniform(10, 18))
        # Dark pit + bright rim highlight
        cv2.ellipse(out, (cx, cy), (rx, ry), 0, 0, 360, (42, 46, 54), -1)
        cv2.ellipse(out, (cx + 2, cy + 2), (rx - 3, ry - 3), 0, 0, 360, (24, 28, 34), -1)
        cv2.ellipse(out, (cx, cy), (rx, ry), 0, 200, 340, (215, 222, 232), 2)
        cv2.ellipse(mask, (cx, cy), (rx + 2, ry + 2), 0, 0, 360, 255, -1)

    elif defect == "crack":
        pts = [(cx, cy)]
        cur_x, cur_y = cx, cy
        base_angle = rng.uniform(0, 2 * np.pi)
        for _ in range(7):
            step = rng.uniform(8, 16)
            base_angle += rng.uniform(-0.65, 0.65)
            cur_x = int(np.clip(cur_x + np.cos(base_angle) * step, 15, w - 15))
            cur_y = int(np.clip(cur_y + np.sin(base_angle) * step, 15, h - 15))
            pts.append((cur_x, cur_y))
        for i in range(len(pts) - 1):
            cv2.line(out, pts[i], pts[i + 1], (15, 16, 20), 3)
            cv2.line(mask, pts[i], pts[i + 1], 255, 8)

    elif defect == "contamination":
        n_blobs = int(rng.integers(3, 7))
        for _ in range(n_blobs):
            ox = int(np.clip(cx + rng.integers(-18, 19), 20, w - 20))
            oy = int(np.clip(cy + rng.integers(-18, 19), 20, h - 20))
            r = int(rng.integers(6, 15))
            color = (38, 64, 92) if rng.random() > 0.5 else (42, 52, 34)  # Rust / oil BGR
            cv2.circle(out, (ox, oy), r, color, -1)
            cv2.circle(mask, (ox, oy), r + 2, 255, -1)
        out = cv2.GaussianBlur(out, (3, 3), 0.6)

    return out, mask


def generate_sample(
    product: ProductType | None = None,
    defect: DefectClass | None = None,
    size: int = 224,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, ProductType, DefectClass]:
    """Generate a single synthetic industrial inspection image + ground-truth mask."""
    rng = np.random.default_rng(seed)
    chosen_product: ProductType = product or PRODUCT_TYPES[int(rng.integers(0, len(PRODUCT_TYPES)))]
    chosen_defect: DefectClass = defect or DEFECT_CLASSES[int(rng.integers(0, len(DEFECT_CLASSES)))]

    base = _draw_base_product(chosen_product, size=size, rng=rng)
    img, mask = _apply_defect(base, chosen_defect, rng=rng)
    return img, mask, chosen_product, chosen_defect


def build_dataset(
    output_dir: Path,
    samples_per_class: int = 40,
    size: int = 224,
    seed: int = 42,
) -> Path:
    """Create train/val/test dataset directories on disk with metadata manifest."""
    rng = np.random.default_rng(seed)
    splits = {
        "train": int(samples_per_class * 0.65),
        "val": int(samples_per_class * 0.15),
        "test": int(samples_per_class * 0.20),
    }

    manifest: list[dict] = []
    idx = 0
    for split, count in splits.items():
        for defect in DEFECT_CLASSES:
            img_dir = output_dir / split / defect
            mask_dir = output_dir / f"{split}_masks" / defect
            img_dir.mkdir(parents=True, exist_ok=True)
            mask_dir.mkdir(parents=True, exist_ok=True)

            for i in range(count):
                product = PRODUCT_TYPES[(i + idx) % len(PRODUCT_TYPES)]
                img, mask, prod, def_cls = generate_sample(
                    product=product,
                    defect=defect,
                    size=size,
                    seed=int(rng.integers(0, 1_000_000_000)),
                )
                fname = f"{prod}_{def_cls}_{i:04d}.png"
                img_path = img_dir / fname
                mask_path = mask_dir / fname
                cv2.imwrite(str(img_path), img)
                cv2.imwrite(str(mask_path), mask)
                manifest.append(
                    {
                        "split": split,
                        "product": prod,
                        "defect": def_cls,
                        "is_defect": def_cls != "good",
                        "image_path": str(img_path),
                        "mask_path": str(mask_path),
                    }
                )
                idx += 1

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
