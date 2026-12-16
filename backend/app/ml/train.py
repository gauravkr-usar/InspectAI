"""End-to-end training, evaluation (Precision, Recall, F1, AUROC) & MLflow tracking."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from app.config import settings
from app.ml.dataset_gen import DEFECT_CLASSES, build_dataset
from app.ml.model import AnomalyAutoencoder, DefectCNN
from app.ml.preprocessing import preprocess_image


class IndustrialDataset(Dataset):
    def __init__(self, manifest_rows: list[dict], only_good: bool = False) -> None:
        if only_good:
            self.rows = [r for r in manifest_rows if r["defect"] == "good"]
        else:
            self.rows = manifest_rows
        self.label_to_idx = {c: i for i, c in enumerate(DEFECT_CLASSES)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.rows[idx]
        bgr = cv2.imread(row["image_path"], cv2.IMREAD_COLOR)
        prep = preprocess_image(bgr, size=settings.image_size)
        rgb = cv2.cvtColor(prep["enhanced"], cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)
        label = self.label_to_idx[row["defect"]]
        return tensor, label


def train_and_evaluate(
    samples_per_class: int = 50,
    cnn_epochs: int = 12,
    ae_epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
) -> dict:
    """Generate dataset (if needed), train DefectCNN + AnomalyAutoencoder, evaluate & log to MLflow."""
    start_time = time.time()
    manifest_path = settings.dataset_dir / "manifest.json"
    if not manifest_path.exists():
        build_dataset(settings.dataset_dir, samples_per_class=samples_per_class, size=settings.image_size)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_rows = [r for r in manifest if r["split"] == "train"]
    val_rows = [r for r in manifest if r["split"] == "val"]
    test_rows = [r for r in manifest if r["split"] == "test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = DataLoader(IndustrialDataset(train_rows), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(IndustrialDataset(val_rows), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(IndustrialDataset(test_rows), batch_size=batch_size, shuffle=False)
    ae_loader = DataLoader(IndustrialDataset(train_rows, only_good=True), batch_size=batch_size, shuffle=True)

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name=f"inspectai-cnn-ae-{int(time.time())}") as run:
        mlflow.log_params(
            {
                "samples_per_class": samples_per_class,
                "cnn_epochs": cnn_epochs,
                "ae_epochs": ae_epochs,
                "batch_size": batch_size,
                "lr": lr,
                "image_size": settings.image_size,
                "device": str(device),
            }
        )

        # 1. Train Supervised DefectCNN
        cnn = DefectCNN().to(device)
        optimizer = torch.optim.AdamW(cnn.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cnn_epochs)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        best_cnn_state = None

        for epoch in range(cnn_epochs):
            cnn.train()
            train_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits, _ = cnn(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * x.size(0)
            scheduler.step()

            cnn.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    logits, _ = cnn(x)
                    preds = logits.argmax(dim=1)
                    correct += int((preds == y).sum().item())
                    total += y.size(0)
            val_acc = correct / max(total, 1)
            mlflow.log_metrics({"train_loss": train_loss / max(len(train_rows), 1), "val_acc": val_acc}, step=epoch)
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_cnn_state = {k: v.cpu().clone() for k, v in cnn.state_dict().items()}

        if best_cnn_state is not None:
            cnn.load_state_dict(best_cnn_state)
        cnn.eval()

        # 2. Train Unsupervised AnomalyAutoencoder on GOOD images only
        ae = AnomalyAutoencoder().to(device)
        ae_opt = torch.optim.Adam(ae.parameters(), lr=lr)
        ae_crit = nn.L1Loss()

        for epoch in range(ae_epochs):
            ae.train()
            ae_loss = 0.0
            for x, _ in ae_loader:
                x = x.to(device)
                ae_opt.zero_grad()
                recon = ae(x)
                loss = ae_crit(recon, x)
                loss.backward()
                ae_opt.step()
                ae_loss += loss.item() * x.size(0)
            mlflow.log_metric("ae_l1_loss", ae_loss / max(len(ae_loader.dataset), 1), step=epoch)

        ae.eval()

        # Calibrate AE baseline on GOOD training images
        good_p98_errors: list[float] = []
        with torch.no_grad():
            for x, _ in ae_loader:
                x = x.to(device)
                recon = ae(x)
                diff = torch.abs(x - recon).mean(dim=1).cpu().numpy()
                for d in diff:
                    good_p98_errors.append(float(np.percentile(d, 98)))

        ae_baseline_mean = float(np.mean(good_p98_errors))
        ae_baseline_std = float(np.std(good_p98_errors))

        # 3. Evaluate on held-out test set
        y_true_mc: list[int] = []
        y_pred_mc: list[int] = []
        y_true_bin: list[int] = []
        y_score_bin: list[float] = []

        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device)
                logits, _ = cnn(x)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                recon = ae(x)
                diff = torch.abs(x - recon).mean(dim=1).cpu().numpy()

                for i in range(len(y)):
                    true_cls = int(y[i].item())
                    pred_cls = int(np.argmax(probs[i]))
                    defect_prob = float(1.0 - probs[i][0])

                    p98 = float(np.percentile(diff[i], 98))
                    z = max(0.0, (p98 - ae_baseline_mean) / (ae_baseline_std + 1e-6))
                    ae_score = float(1.0 - np.exp(-0.35 * z))
                    fused_score = 0.55 * defect_prob + 0.45 * ae_score

                    y_true_mc.append(true_cls)
                    y_pred_mc.append(pred_cls)
                    y_true_bin.append(0 if true_cls == 0 else 1)
                    y_score_bin.append(fused_score)

        y_pred_bin = [1 if s >= settings.review_threshold else 0 for s in y_score_bin]

        precision = float(precision_score(y_true_bin, y_pred_bin, zero_division=0))
        recall = float(recall_score(y_true_bin, y_pred_bin, zero_division=0))
        f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
        auroc = float(roc_auc_score(y_true_bin, y_score_bin)) if len(set(y_true_bin)) > 1 else 1.0
        macro_f1 = float(f1_score(y_true_mc, y_pred_mc, average="macro", zero_division=0))
        cm = confusion_matrix(y_true_mc, y_pred_mc, labels=list(range(len(DEFECT_CLASSES)))).tolist()

        metrics = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "auroc": round(auroc, 4),
            "macro_f1": round(macro_f1, 4),
            "val_accuracy": round(best_val_acc, 4),
            "test_samples": len(y_true_mc),
            "confusion_matrix": cm,
            "classes": DEFECT_CLASSES,
            "mlflow_run_id": run.info.run_id,
            "training_seconds": round(time.time() - start_time, 2),
        }

        mlflow.log_metrics(
            {
                "test_precision": precision,
                "test_recall": recall,
                "test_f1": f1,
                "test_auroc": auroc,
                "test_macro_f1": macro_f1,
            }
        )

        # Save weights & metadata
        cnn_path = settings.model_dir / "defect_cnn.pt"
        ae_path = settings.model_dir / "anomaly_ae.pt"
        meta_path = settings.model_dir / "model_meta.json"
        eval_path = settings.model_dir / "eval_metrics.json"

        torch.save(cnn.state_dict(), cnn_path)
        torch.save(ae.state_dict(), ae_path)
        meta_path.write_text(
            json.dumps(
                {
                    "ae_baseline_mean": ae_baseline_mean,
                    "ae_baseline_std": ae_baseline_std,
                    "classes": DEFECT_CLASSES,
                    "image_size": settings.image_size,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        eval_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        mlflow.log_artifact(str(cnn_path))
        mlflow.log_artifact(str(ae_path))
        mlflow.log_artifact(str(eval_path))

        return metrics


if __name__ == "__main__":
    result = train_and_evaluate()
    print(json.dumps(result, indent=2))
