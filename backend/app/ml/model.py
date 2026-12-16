"""Deep Learning Defect Classifier, Unsupervised Anomaly Autoencoder, Grad-CAM & Localization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from app.config import settings
from app.ml.dataset_gen import DEFECT_CLASSES
from app.ml.preprocessing import preprocess_image


class ConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.conv(x) + self.shortcut(x), inplace=True)


class DefectCNN(nn.Module):
    """Residual CNN classifier for industrial surface defect classification + Grad-CAM."""

    def __init__(self, num_classes: int = len(DEFECT_CLASSES)) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ConvBlock(32, 64, stride=2)
        self.layer2 = ConvBlock(64, 128, stride=2)
        self.layer3 = ConvBlock(128, 256, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        feat_map = self.layer3(x)  # (B, 256, H/16, W/16) -> 14x14 for 224x224
        pooled = self.pool(feat_map).flatten(1)
        logits = self.classifier(pooled)
        return logits, feat_map


class AnomalyAutoencoder(nn.Module):
    """Convolutional Autoencoder trained exclusively on GOOD samples for unknown defect detection."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(96, 48, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(48, 24, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(24, 3, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


@dataclass
class DetectedRegion:
    label: str
    zone: str
    bbox: list[int]  # [x, y, w, h]
    confidence: float
    area_pct: float
    severity: str


def _assign_zone(cx: float, cy: float, size: int) -> str:
    half = size / 2.0
    if cy < half and cx < half:
        return "Zone A"
    if cy < half and cx >= half:
        return "Zone B"
    if cy >= half and cx < half:
        return "Zone C"
    return "Zone D"


def _compute_severity(area_pct: float, score: float) -> str:
    combined = 0.65 * score + 0.35 * min(area_pct / 8.0, 1.0)
    if combined >= 0.80:
        return "CRITICAL"
    if combined >= 0.60:
        return "HIGH"
    if combined >= 0.40:
        return "MEDIUM"
    return "LOW"


class InspectAIEngine:
    """End-to-end CV + DL + Anomaly Detection inference engine."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or settings.model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cnn = DefectCNN().to(self.device)
        self.ae = AnomalyAutoencoder().to(self.device)
        self.is_trained = False
        self.ae_baseline_mean = 0.015
        self.ae_baseline_std = 0.008
        self.load_weights()

    def load_weights(self) -> bool:
        cnn_path = self.model_dir / "defect_cnn.pt"
        ae_path = self.model_dir / "anomaly_ae.pt"
        meta_path = self.model_dir / "model_meta.json"

        if cnn_path.exists() and ae_path.exists():
            self.cnn.load_state_dict(torch.load(cnn_path, map_location=self.device, weights_only=True))
            self.ae.load_state_dict(torch.load(ae_path, map_location=self.device, weights_only=True))
            self.cnn.eval()
            self.ae.eval()
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                self.ae_baseline_mean = float(meta.get("ae_baseline_mean", 0.015))
                self.ae_baseline_std = float(meta.get("ae_baseline_std", 0.008))
            self.is_trained = True
            return True
        self.cnn.eval()
        self.ae.eval()
        return False

    def _to_tensor(self, img_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        return tensor

    def _gradcam(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        """Compute Grad-CAM spatial heatmap from DefectCNN's last conv layer."""
        self.cnn.zero_grad()
        tensor_req = tensor.clone().detach().requires_grad_(True)
        logits, feat_map = self.cnn(tensor_req)
        feat_map.retain_grad()
        score = logits[0, class_idx]
        score.backward()

        grads = feat_map.grad  # (1, C, h, w)
        if grads is None:
            return np.zeros((settings.image_size, settings.image_size), dtype=np.float32)

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * feat_map).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam_np = cam.squeeze().detach().cpu().numpy()
        if cam_np.max() > 1e-6:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        cam_resized = cv2.resize(cam_np, (settings.image_size, settings.image_size))
        return cam_resized.astype(np.float32)

    def inspect(
        self,
        image_bgr: np.ndarray,
        review_threshold: float | None = None,
        reject_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run full CV + DL + Anomaly inspection on a single BGR image."""
        rev_thr = review_threshold if review_threshold is not None else settings.review_threshold
        rej_thr = reject_threshold if reject_threshold is not None else settings.reject_threshold

        prep = preprocess_image(image_bgr, size=settings.image_size)
        resized = prep["resized"]
        enhanced = prep["enhanced"]

        tensor = self._to_tensor(enhanced)

        # 1. Supervised CNN classification
        with torch.no_grad():
            logits, _ = self.cnn(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = DEFECT_CLASSES[pred_idx]
        pred_conf = float(probs[pred_idx])
        defect_prob = float(1.0 - probs[0])  # 1 - P(good)

        # 2. Unsupervised Autoencoder reconstruction anomaly map (catches unknown defects)
        with torch.no_grad():
            recon = self.ae(tensor)
            diff = torch.abs(tensor - recon).mean(dim=1).squeeze(0).cpu().numpy()

        diff_smooth = cv2.GaussianBlur(diff, (11, 11), 2.5)
        z_score = max(0.0, (float(np.percentile(diff_smooth, 98)) - self.ae_baseline_mean) / (self.ae_baseline_std + 1e-6))
        ae_anomaly_score = float(1.0 - np.exp(-0.35 * z_score))

        # Normalize reconstruction map to [0, 1]
        norm_scale = max(self.ae_baseline_mean * 4.5, 0.06)
        ae_map = np.clip((diff_smooth - self.ae_baseline_mean * 0.8) / norm_scale, 0.0, 1.0)

        # 3. Grad-CAM visual explanation for defect class
        target_cls = pred_idx if pred_idx != 0 else int(np.argmax(probs[1:]) + 1)
        cam_map = self._gradcam(tensor, target_cls)

        # Fuse reconstruction anomaly map (pixel-accurate) + Grad-CAM (semantic)
        if pred_idx == 0:
            fused_map = 0.75 * ae_map + 0.25 * cam_map * defect_prob
        else:
            fused_map = 0.60 * ae_map + 0.40 * cam_map

        fused_map = np.clip(fused_map, 0.0, 1.0)
        overall_anomaly_score = float(np.clip(0.55 * defect_prob + 0.45 * ae_anomaly_score, 0.0, 1.0))

        # 4. Localize defective regions with OpenCV contours
        regions: list[DetectedRegion] = []
        binary_mask = (fused_map > 0.42).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        total_pixels = float(settings.image_size * settings.image_size)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 35:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            area_pct = round((area / total_pixels) * 100.0, 2)
            region_score = float(np.max(fused_map[y : y + h, x : x + w]))
            zone = _assign_zone(x + w / 2.0, y + h / 2.0, settings.image_size)
            label = pred_class if pred_class != "good" else "unknown_anomaly"
            regions.append(
                DetectedRegion(
                    label=label,
                    zone=zone,
                    bbox=[int(x), int(y), int(w), int(h)],
                    confidence=round(max(pred_conf if pred_class != "good" else ae_anomaly_score, region_score), 4),
                    area_pct=area_pct,
                    severity=_compute_severity(area_pct, region_score),
                )
            )

        # 5. Decision logic: PASS / REVIEW / REJECT
        if overall_anomaly_score >= rej_thr or (pred_class != "good" and pred_conf >= 0.78):
            decision = "REJECT"
        elif overall_anomaly_score >= rev_thr or len(regions) > 0:
            decision = "REVIEW"
        else:
            decision = "PASS"

        if decision == "PASS":
            final_label = "good"
            severity = "NONE"
            display_conf = float(probs[0]) if pred_class == "good" else (1.0 - overall_anomaly_score)
        else:
            final_label = pred_class if pred_class != "good" else "unknown_anomaly"
            severity = regions[0].severity if regions else _compute_severity(1.0, overall_anomaly_score)
            display_conf = max(pred_conf, overall_anomaly_score)

        # 6. Render visual explanation heatmap & annotated overlay
        heatmap_u8 = np.uint8(np.clip(fused_map * 255.0, 0, 255))
        heatmap_color = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(resized, 0.62, heatmap_color, 0.38, 0)

        for reg in regions:
            x, y, w, h = reg.bbox
            color = (68, 68, 239) if decision == "REJECT" else (36, 179, 245)  # BGR red / amber
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
            tag = f"{reg.label.upper()} ({reg.zone})"
            cv2.putText(
                overlay,
                tag,
                (x, max(14, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return {
            "decision": decision,
            "defect_type": final_label,
            "confidence": round(float(np.clip(display_conf, 0.0, 0.999)), 4),
            "anomaly_score": round(overall_anomaly_score, 4),
            "ae_anomaly_score": round(ae_anomaly_score, 4),
            "severity": severity,
            "class_probabilities": {cls: round(float(p), 4) for cls, p in zip(DEFECT_CLASSES, probs)},
            "regions": [
                {
                    "label": r.label,
                    "zone": r.zone,
                    "bbox": r.bbox,
                    "confidence": r.confidence,
                    "area_pct": r.area_pct,
                    "severity": r.severity,
                }
                for r in regions
            ],
            "cv_metrics": {
                "sharpness": round(float(prep["sharpness"]), 2),
                "contrast": round(float(prep["contrast"]), 2),
                "edge_density": round(float(prep["edge_density"]), 4),
            },
            "original_bgr": resized,
            "heatmap_bgr": heatmap_color,
            "overlay_bgr": overlay,
        }


_engine: InspectAIEngine | None = None


def get_engine() -> InspectAIEngine:
    global _engine
    if _engine is None:
        _engine = InspectAIEngine()
    return _engine
