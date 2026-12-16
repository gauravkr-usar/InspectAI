"""FastAPI backend for InspectAI – Intelligent Industrial Quality Inspection."""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.config import settings
from app.database import InspectionRecord, get_db, init_db
from app.ml.analytics import compute_quality_analytics
from app.ml.dataset_gen import DEFECT_CLASSES, PRODUCT_TYPES, generate_sample
from app.ml.model import get_engine
from app.ml.preprocessing import decode_image_bytes
from app.ml.train import train_and_evaluate
from app.schemas import CalibrateRequest, InspectionOut, SimulateRequest


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    get_engine()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Industrial Computer Vision, Deep Learning & Anomaly Detection Quality Inspection API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/artifacts", StaticFiles(directory=str(settings.artifacts_dir)), name="artifacts")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="assets")


def _record_to_out(rec: InspectionRecord) -> InspectionOut:
    return InspectionOut(
        id=rec.id,
        part_id=rec.part_id,
        line_station=rec.line_station,
        product_type=rec.product_type,
        decision=rec.decision,
        defect_type=rec.defect_type,
        confidence=rec.confidence,
        anomaly_score=rec.anomaly_score,
        severity=rec.severity,
        regions=json.loads(rec.regions_json),
        cv_metrics=json.loads(rec.cv_metrics_json),
        class_probabilities=json.loads(rec.class_probs_json),
        original_url=rec.original_url,
        heatmap_url=rec.heatmap_url,
        overlay_url=rec.overlay_url,
        created_at=rec.created_at,
    )


def _save_and_record(
    db: Session,
    image_bgr,
    product_type: str,
    line_station: str,
) -> InspectionOut:
    engine = get_engine()
    result = engine.inspect(image_bgr)

    part_id = f"PRT-{uuid.uuid4().hex[:6].upper()}"
    orig_name = f"{part_id}_orig.png"
    heat_name = f"{part_id}_heat.png"
    over_name = f"{part_id}_overlay.png"

    cv2.imwrite(str(settings.artifacts_dir / orig_name), result["original_bgr"])
    cv2.imwrite(str(settings.artifacts_dir / heat_name), result["heatmap_bgr"])
    cv2.imwrite(str(settings.artifacts_dir / over_name), result["overlay_bgr"])

    record = InspectionRecord(
        part_id=part_id,
        line_station=line_station,
        product_type=product_type,
        decision=result["decision"],
        defect_type=result["defect_type"],
        confidence=result["confidence"],
        anomaly_score=result["anomaly_score"],
        severity=result["severity"],
        regions_json=json.dumps(result["regions"]),
        cv_metrics_json=json.dumps(result["cv_metrics"]),
        class_probs_json=json.dumps(result["class_probabilities"]),
        original_url=f"/artifacts/{orig_name}",
        heatmap_url=f"/artifacts/{heat_name}",
        overlay_url=f"/artifacts/{over_name}",
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return _record_to_out(record)


@app.get("/api/health")
def health_check():
    engine = get_engine()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "model_trained": engine.is_trained,
        "thresholds": {
            "review_threshold": settings.review_threshold,
            "reject_threshold": settings.reject_threshold,
        },
    }


@app.post("/api/inspect", response_model=InspectionOut)
async def inspect_uploaded_image(
    file: UploadFile = File(...),
    product_type: str = Form("metal_plate"),
    line_station: str = Form("Line 3 - Station 3B"),
    db: Session = Depends(get_db),
):
    raw = await file.read()
    try:
        bgr = decode_image_bytes(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _save_and_record(db, bgr, product_type=product_type, line_station=line_station)


@app.post("/api/inspect/simulate", response_model=list[InspectionOut])
def simulate_inspection(req: SimulateRequest, db: Session = Depends(get_db)):
    """Simulate factory camera captures for live testing and demos."""
    outputs: list[InspectionOut] = []
    for _ in range(req.count):
        prod = req.product_type if req.product_type in PRODUCT_TYPES else None
        defect = req.defect_type if req.defect_type in DEFECT_CLASSES else None
        img_bgr, _mask, chosen_prod, _chosen_def = generate_sample(product=prod, defect=defect, size=settings.image_size)
        outputs.append(_save_and_record(db, img_bgr, product_type=chosen_prod, line_station=req.line_station))
    return outputs


@app.get("/api/inspections", response_model=list[InspectionOut])
def list_inspections(
    decision: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    stmt = select(InspectionRecord).order_by(desc(InspectionRecord.created_at)).limit(limit)
    if decision and decision in {"PASS", "REVIEW", "REJECT"}:
        stmt = (
            select(InspectionRecord)
            .where(InspectionRecord.decision == decision)
            .order_by(desc(InspectionRecord.created_at))
            .limit(limit)
        )
    rows = db.scalars(stmt).all()
    return [_record_to_out(r) for r in rows]


@app.get("/api/inspections/{part_id}", response_model=InspectionOut)
def get_inspection(part_id: str, db: Session = Depends(get_db)):
    rec = db.scalar(select(InspectionRecord).where(InspectionRecord.part_id == part_id))
    if rec is None:
        raise HTTPException(status_code=404, detail="Inspection record not found")
    return _record_to_out(rec)


@app.get("/api/inspections/{part_id}/report")
def download_inspection_report(
    part_id: str,
    fmt: str = Query(default="markdown", pattern="^(markdown|json)$"),
    db: Session = Depends(get_db),
):
    rec = db.scalar(select(InspectionRecord).where(InspectionRecord.part_id == part_id))
    if rec is None:
        raise HTTPException(status_code=404, detail="Inspection record not found")

    out = _record_to_out(rec)
    if fmt == "json":
        return JSONResponse(content=out.model_dump(mode="json"))

    regions_md = "\n".join(
        f"- **{r.label.upper()}** in `{r.zone}` | Severity: `{r.severity}` | Area: `{r.area_pct}%` | Confidence: `{r.confidence * 100:.1f}%` | BBox: `{r.bbox}`"
        for r in out.regions
    ) or "- No localized defect regions detected."

    md = f"""# InspectAI Quality Inspection Report

- **Part ID:** `{out.part_id}`
- **Timestamp (UTC):** {out.created_at.isoformat()}
- **Station:** {out.line_station}
- **Product Type:** {out.product_type}
- **Final Decision:** **{out.decision}**
- **Primary Classification:** `{out.defect_type}`
- **Severity:** `{out.severity}`
- **Confidence:** `{out.confidence * 100:.2f}%`
- **Fused Anomaly Score:** `{out.anomaly_score:.4f}`

## Localized Defect Regions
{regions_md}

## OpenCV Image Quality Metrics
- **Sharpness (Laplacian Var):** {out.cv_metrics.get('sharpness')}
- **Contrast (Luminance Std):** {out.cv_metrics.get('contrast')}
- **Edge Density:** {out.cv_metrics.get('edge_density')}
"""
    return PlainTextResponse(
        content=md,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{out.part_id}_report.md"'},
    )


@app.get("/api/metrics/summary")
def metrics_summary(db: Session = Depends(get_db)):
    rows = db.scalars(select(InspectionRecord).order_by(desc(InspectionRecord.created_at)).limit(500)).all()
    records = [
        {
            "part_id": r.part_id,
            "decision": r.decision,
            "defect_type": r.defect_type,
            "confidence": r.confidence,
            "anomaly_score": r.anomaly_score,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]
    return compute_quality_analytics(records)


@app.get("/api/metrics/model")
def model_metrics():
    eval_path = settings.model_dir / "eval_metrics.json"
    if eval_path.exists():
        return json.loads(eval_path.read_text(encoding="utf-8"))
    return {
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "auroc": 0.0,
        "macro_f1": 0.0,
        "val_accuracy": 0.0,
        "test_samples": 0,
        "confusion_matrix": [],
        "classes": DEFECT_CLASSES,
        "mlflow_run_id": None,
        "note": "Model has not been trained yet. Run POST /api/train or python -m app.ml.train.",
    }


@app.post("/api/calibrate")
def calibrate_thresholds(req: CalibrateRequest):
    if req.review_threshold >= req.reject_threshold:
        raise HTTPException(status_code=400, detail="review_threshold must be less than reject_threshold")
    settings.review_threshold = req.review_threshold
    settings.reject_threshold = req.reject_threshold
    return {
        "status": "updated",
        "review_threshold": settings.review_threshold,
        "reject_threshold": settings.reject_threshold,
    }


@app.post("/api/train")
def trigger_training():
    metrics = train_and_evaluate()
    get_engine().load_weights()
    return {"status": "completed", "metrics": metrics}


if STATIC_DIR.exists():
    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = STATIC_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(STATIC_DIR / "index.html")
