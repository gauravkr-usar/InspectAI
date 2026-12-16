"""Classical ML Quality Analytics & Statistical Process Control (SPC) for InspectAI."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np
from sklearn.ensemble import IsolationForest


def compute_quality_analytics(records: Sequence[dict]) -> dict:
    """Analyze inspection history using classical ML (IsolationForest drift + SPC control limits)."""
    if not records:
        return {
            "total_inspected": 0,
            "pass_count": 0,
            "review_count": 0,
            "reject_count": 0,
            "pass_rate": 0.0,
            "avg_confidence": 0.0,
            "defect_breakdown": [],
            "spc_control": {
                "mean_anomaly": 0.0,
                "ucl": 0.0,
                "lcl": 0.0,
                "drift_alerts": 0,
            },
            "timeline": [],
        }

    total = len(records)
    pass_count = sum(1 for r in records if r["decision"] == "PASS")
    review_count = sum(1 for r in records if r["decision"] == "REVIEW")
    reject_count = sum(1 for r in records if r["decision"] == "REJECT")

    defect_counts = Counter(
        r["defect_type"] for r in records if r["decision"] != "PASS" and r["defect_type"] != "good"
    )
    defect_total = max(sum(defect_counts.values()), 1)
    defect_breakdown = [
        {
            "defect_type": k,
            "count": v,
            "percentage": round((v / defect_total) * 100.0, 1),
        }
        for k, v in defect_counts.most_common()
    ]

    scores = np.array([float(r["anomaly_score"]) for r in records], dtype=np.float64)
    confs = np.array([float(r["confidence"]) for r in records], dtype=np.float64)

    mean_anom = float(np.mean(scores))
    std_anom = float(np.std(scores))
    ucl = round(min(1.0, mean_anom + 3.0 * std_anom), 4)
    lcl = round(max(0.0, mean_anom - 3.0 * std_anom), 4)

    # Classical ML: IsolationForest on (anomaly_score, confidence) to flag process drift outliers
    drift_alerts = 0
    if total >= 10:
        features = np.column_stack([scores, confs])
        iso = IsolationForest(contamination=0.08, random_state=42)
        preds = iso.fit_predict(features)
        drift_alerts = int(np.sum(preds == -1))

    # Build chronological timeline (bucketed by last 12 points or hourly)
    ordered = list(reversed(records))[-20:]
    timeline = [
        {
            "part_id": r["part_id"],
            "timestamp": r["created_at"],
            "anomaly_score": round(float(r["anomaly_score"]), 4),
            "decision": r["decision"],
            "defect_type": r["defect_type"],
        }
        for r in ordered
    ]

    return {
        "total_inspected": total,
        "pass_count": pass_count,
        "review_count": review_count,
        "reject_count": reject_count,
        "pass_rate": round((pass_count / total) * 100.0, 2),
        "review_rate": round((review_count / total) * 100.0, 2),
        "reject_rate": round((reject_count / total) * 100.0, 2),
        "avg_confidence": round(float(np.mean(confs)) * 100.0, 2),
        "defect_breakdown": defect_breakdown,
        "spc_control": {
            "mean_anomaly": round(mean_anom, 4),
            "ucl": ucl,
            "lcl": lcl,
            "drift_alerts": drift_alerts,
        },
        "timeline": timeline,
    }
