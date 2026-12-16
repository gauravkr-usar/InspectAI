"""Pydantic schemas for InspectAI FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class RegionOut(BaseModel):
    label: str
    zone: str
    bbox: list[int]
    confidence: float
    area_pct: float
    severity: str


class InspectionOut(BaseModel):
    id: int
    part_id: str
    line_station: str
    product_type: str
    decision: str
    defect_type: str
    confidence: float
    anomaly_score: float
    severity: str
    regions: list[RegionOut]
    cv_metrics: dict[str, Any]
    class_probabilities: dict[str, float]
    original_url: str
    heatmap_url: str
    overlay_url: str
    created_at: datetime


class SimulateRequest(BaseModel):
    product_type: str | None = None
    defect_type: str | None = None
    line_station: str = "Line 3 - Station 3B"
    count: int = Field(default=1, ge=1, le=20)


class CalibrateRequest(BaseModel):
    review_threshold: float = Field(ge=0.05, le=0.90)
    reject_threshold: float = Field(ge=0.10, le=0.99)
