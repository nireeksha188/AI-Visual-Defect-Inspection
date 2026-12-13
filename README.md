# AI-Based Visual Defect Inspection System

An end-to-end industrial visual quality inspection web application for classifying metal fastener images as **OK** (Acceptable) or **NG** (Defective) using **PyTorch ResNet18**, **FastAPI**, **OpenCV / Pillow**, **SQLite**, and **React + Tailwind CSS + Recharts**.

---

## Project Structure

```text
AI-Visual-Defect-Inspection/
├── backend/
│   ├── app/
│   │   ├── config.py                  # Paths, allowed image types, class mapping
│   │   ├── main.py                    # FastAPI app, CORS, /uploads static mount
│   │   ├── database/
│   │   │   └── db.py                  # SQLAlchemy SQLite engine & ORM models
│   │   ├── routes/
│   │   │   └── inspection.py          # REST API endpoints (/api/...)
│   │   ├── schemas/
│   │   │   └── inspection.py          # Pydantic request/response schemas
│   │   └── services/
│   │       ├── preprocessing.py       # OpenCV validation & Pillow ResNet18 transforms
│   │       └── model.py               # ResNet18 .pth loader & temporary mock fallback
│   ├── models/                        # Place trained .pth file from Google Colab here
│   ├── uploads/                       # Stored inspection images (auto-created)
│   ├── inspection.db                  # SQLite database (auto-created on startup)
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api/client.js              # Axios API client
│   │   ├── components/
│   │   │   ├── DashboardView.jsx
│   │   │   ├── NewInspectionView.jsx
│   │   │   ├── InspectionResultsView.jsx
│   │   │   ├── InspectionHistoryView.jsx
│   │   │   ├── AnalyticsView.jsx
│   │   │   └── StatusBadge.jsx
│   │   ├── App.jsx
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
└── ml/                                # Dataset, Colab notebook, training scripts
```

---

## Running the Application

### 1. Start the Backend (FastAPI)

```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

- API Docs (Swagger UI): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 2. Start the Frontend (React + Vite)

```powershell
cd frontend
npm run dev
```

- Open `http://localhost:5173` in your browser.
- Vite proxies `/api` and `/uploads` requests automatically to `http://127.0.0.1:8000`.

---

## Connecting Your Trained ResNet18 Model (.pth) from Google Colab

1. Export your trained PyTorch ResNet18 model weights from Google Colab:
   ```python
   torch.save({
       "model_state_dict": model.state_dict(),
       "class_names": ["NG", "OK"],  # match your dataset folder order
   }, "resnet18_fastener.pth")
   ```
   *(Raw `torch.save(model.state_dict(), "resnet18_fastener.pth")` is also supported; default class order is `["NG", "OK"]`, configurable via `CLASS_NAMES="OK,NG"`.)*
2. Place `resnet18_fastener.pth` (or any `.pth` file) inside `backend/models/`.
3. Click **Reload** in the Dashboard's AI Inference Engine card (or restart the backend).
4. The header badge automatically switches from **Mock Mode** to **ResNet18**.
