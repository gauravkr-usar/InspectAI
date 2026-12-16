from io import BytesIO

import cv2
from fastapi.testclient import TestClient

from app.main import app
from app.ml.dataset_gen import generate_sample


def test_health_and_simulate_and_report():
    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        # Simulate a defective metal plate inspection
        sim = client.post(
            "/api/inspect/simulate",
            json={"product_type": "metal_plate", "defect_type": "scratch", "count": 1},
        )
        assert sim.status_code == 200
        items = sim.json()
        assert len(items) == 1
        part = items[0]
        assert part["part_id"].startswith("PRT-")
        assert part["decision"] in {"PASS", "REVIEW", "REJECT"}

        # Report download
        rep = client.get(f"/api/inspections/{part['part_id']}/report?fmt=markdown")
        assert rep.status_code == 200
        assert "InspectAI Quality Inspection Report" in rep.text

        # Summary analytics
        summary = client.get("/api/metrics/summary")
        assert summary.status_code == 200
        assert summary.json()["total_inspected"] >= 1


def test_upload_inspect_and_calibrate():
    img, _, _, _ = generate_sample(product="bottle", defect="dent", size=224, seed=123)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    with TestClient(app) as client:
        res = client.post(
            "/api/inspect",
            files={"file": ("bottle_dent.png", BytesIO(buf.tobytes()), "image/png")},
            data={"product_type": "bottle", "line_station": "Line 1 - Station 1A"},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["product_type"] == "bottle"

        cal = client.post("/api/calibrate", json={"review_threshold": 0.30, "reject_threshold": 0.65})
        assert cal.status_code == 200
        assert cal.json()["review_threshold"] == 0.30

        bad_cal = client.post("/api/calibrate", json={"review_threshold": 0.80, "reject_threshold": 0.50})
        assert bad_cal.status_code == 400
