# InspectAI — Intelligent Industrial Quality Inspection

**InspectAI** is an end-to-end Computer Vision, Deep Learning, Anomaly Detection, and MLOps platform built for automated manufacturing quality inspection. It replaces slow, inconsistent manual visual inspection with real-time defect detection, pixel-level localization, visual explainability heatmaps, statistical quality analytics, and automated inspection reporting.

---

## Key Capabilities

- **Automated Product Inspection (`PASS` / `REVIEW` / `REJECT`)**: Classifies parts in real time and flags uncertain borderline samples for human review.
- **Known Defect Classification (`DefectCNN`)**: Residual PyTorch CNN trained on `good`, `scratch`, `dent`, `crack`, and `contamination` classes.
- **Unknown Defect Detection (`AnomalyAutoencoder`)**: Unsupervised convolutional autoencoder trained exclusively on `good` parts to catch novel, unseen defects via L1 reconstruction error.
- **Defect Localization & Visual Explanation**: Fuses **Grad-CAM** saliency maps with Autoencoder reconstruction error maps, then applies OpenCV morphological contour extraction to localize defects into bounding boxes, factory quadrants (`Zone A`–`Zone D`), area %, and severity (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
- **Classical ML Quality Analytics & SPC**: Tracks defect distributions, Statistical Process Control limits (`mean_anomaly`, `UCL`, `LCL`), and runs `IsolationForest` to detect process drift outliers.
- **MLOps Experiment Tracking**: Logs hyperparameters, training curves, test evaluation metrics (**Precision, Recall, F1, AUROC, Confusion Matrix**), and model checkpoints to **MLflow**.
- **Quality Inspection Reports**: Generates downloadable Markdown (`.md`) and JSON (`.json`) inspection reports per part.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Computer Vision** | OpenCV (`cv2` — bilateral denoising, LAB CLAHE, Canny edges, Laplacian sharpness, contour localization, JET heatmaps) |
| **Deep Learning** | PyTorch (`DefectCNN` residual classifier + `AnomalyAutoencoder` + Grad-CAM) |
| **Classical ML & Metrics** | scikit-learn (`IsolationForest`, Precision, Recall, F1, AUROC, Confusion Matrix) |
| **MLOps & Tracking** | MLflow (experiment tracking, metrics, model artifacts) |
| **Backend API** | Python 3.12, FastAPI, Uvicorn, SQLAlchemy, Pydantic |
| **Database** | PostgreSQL 16 (production / Docker), SQLite (local zero-config dev) |
| **Frontend** | React 18, Vite, Lucide Icons, custom industrial dark-mode CSS |
| **Deployment** | Docker, Docker Compose, Nginx |

---

## Dataset Used

InspectAI ships with a **Procedural Industrial Vision Dataset Generator** ([`backend/app/ml/dataset_gen.py`](backend/app/ml/dataset_gen.py)) that synthesizes realistic 224×224 factory camera images with pixel-level ground-truth masks across **4 manufacturing product lines**:
1. **`metal_plate`** — Brushed machined metal plates with corner mounting holes
2. **`bottle`** — Bottle cap & neck rim inspection
3. **`cable`** — Industrial braided/insulated cable harnesses
4. **`electronic_part`** — PCB substrates with copper traces, ICs, and solder pins

And **5 inspection classes**:
- `good` (defect-free baseline)
- `scratch` (linear surface abrasions)
- `dent` (elliptical shadow-rimmed indentations)
- `crack` (jagged structural fractures)
- `contamination` (oil/rust/residue blotches)

> **Using Real Factory / MVTec AD Images**: Place real images in `backend/data/dataset/{train,val,test}/{class_name}/` and update `manifest.json`, or upload any image directly via `POST /api/inspect` or the dashboard **Upload Image** button.

---

## Project Structure

```text
inspectai/
├── backend/
│   ├── app/
│   │   ├── ml/
│   │   │   ├── dataset_gen.py    # Synthetic industrial dataset & mask generator
│   │   │   ├── preprocessing.py  # OpenCV CLAHE, denoising & sharpness metrics
│   │   │   ├── model.py          # DefectCNN, AnomalyAutoencoder, Grad-CAM & localization
│   │   │   ├── analytics.py      # Classical ML (IsolationForest) & SPC control limits
│   │   │   └── train.py          # Training, Precision/Recall/F1/AUROC & MLflow logging
│   │   ├── config.py             # Environment & threshold settings
│   │   ├── database.py           # SQLAlchemy ORM (PostgreSQL / SQLite)
│   │   ├── schemas.py            # Pydantic API schemas
│   │   └── main.py               # FastAPI routes & static artifact serving
│   ├── tests/test_api.py         # Automated pytest API & ML pipeline tests
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── App.jsx               # Vision QC dashboard, reports & MLOps UI
│   │   ├── main.jsx
│   │   └── styles.css
│   ├── nginx.conf
│   ├── Dockerfile
│   └── package.json
└── docker-compose.yml            # PostgreSQL + MLflow + FastAPI + React/Nginx
```

---

## Local Setup & Running

### 1. Backend
```powershell
cd backend
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m app.ml.train
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

### 2. Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** in your browser.

### 3. Docker Compose (PostgreSQL + MLflow + Backend + Frontend)
```powershell
docker compose up --build
```
- **Dashboard**: http://localhost:3000
- **API Docs**: http://localhost:8000/docs
- **MLflow UI**: http://localhost:5000

### 4. Run Tests
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```
