# Technical Audit: AI-Based Visual Defect Inspection System (VisionQC)

**Audit Date:** December 8, 2026  
**Workspace:** `AI-Visual-Defect-Inspection`

---

## 1. Project Overview & Current Features

**VisionQC** is a full-stack visual quality inspection web application for metal fasteners that classifies uploaded images as **OK** (Acceptable) or **NG** (Defective), persists inspection batches and items in SQLite, and generates Grad-CAM defect localization heatmaps for rejected parts.

### Working Features Implemented

- **Quality Control Dashboard** (`frontend/src/components/DashboardView.jsx`, `GET /api/dashboard`)
  - Displays 4 KPI cards: **Total Inspections**, **Accepted Products (OK)**, **Defective Products (NG)**, and **Defect Percentage** (alongside average confidence).
  - Overall OK vs. NG production yield progress bar.
  - **AI Inference Engine** status card displaying loaded status for `body_model.pth` (**Screw Body**) and `head_model.pth` (**Screw Head**), active compute device (`cpu` / `cuda`), and a **Reload** button (`POST /api/model/reload`).
  - **Recent Inspection Batches** table (click any batch row to view its results) and **Latest Fastener Predictions** thumbnail list.
- **New Inspection Workflow** (`frontend/src/components/NewInspectionView.jsx`, `POST /api/inspections/predict`)
  - Interactive target selector for **Screw Body** (`body_model.pth`) vs. **Screw Head** (`head_model.pth`) with live load status indicators (`Loaded` / `Missing`).
  - Optional Batch/Lot Name and Inspection Notes fields.
  - Drag-and-drop zone and file picker supporting **single or multiple** `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp` images (up to 15 MB per file).
  - Live thumbnail preview grid with file sizes, individual remove buttons, **Add More**, **Clear All**, and upload progress tracking.
- **Inspection Results & Explainability** (`frontend/src/components/InspectionResultsView.jsx`)
  - Batch header displaying target badge (`Screw Body` / `Screw Head`), `.pth` model filename, timestamp, and notes.
  - Summary KPI strip: Total Inspected, OK count & %, NG count & %, and batch status (`Zero Defects` vs. `Defects Detected`).
  - Filter tabs (`All`, `OK`, `NG`) and a **Defect Heatmap: ON/OFF** toggle button (shown when any NG item includes a heatmap).
  - Card grid showing `OK · PASS` / `NG · DEFECT` badges, confidence bars, image resolution, inference latency (`ms`), and Grad-CAM heatmap overlays on NG cards when enabled.
  - Click-to-enlarge **Lightbox Modal**: displays **Original Image** and **Defect Location Heatmap** side by side for NG items (or the original image for OK items) with Confidence, Defect Score (NG probability), Resolution, and Inference Time.
- **Inspection History** (`frontend/src/components/InspectionHistoryView.jsx`, `GET /api/inspections`, `GET /api/inspections/{batch_id}`, `DELETE /api/inspections/{batch_id}`)
  - Lists all persisted SQLite inspection batches (currently 7 batches, 47 items, and 7 saved heatmaps in `backend/inspection.db`).
  - Search by batch name, filter by target model (`All Models`, `Screw Body`, `Screw Head`), filter by defect status (`All Batches`, `Contains Defects`, `Zero Defects`), click **View** to open batch results, or **Delete** to remove the batch and delete its stored original and heatmap image files.
- **Analytics** (`frontend/src/components/AnalyticsView.jsx`, `GET /api/analytics`)
  - Interactive Recharts visualizations:
    - **OK vs NG Distribution** (donut chart)
    - **Inspection Volume by Batch** (stacked bar chart)
    - **Batch Defect Rate Trend (%)** (area chart)
    - **Model Confidence Distribution** (grouped bar chart across `< 70%`, `70–80%`, `80–90%`, `90–100%`)
- **Standalone ML CLI** (`ml/predict.py`)
  - Command-line inference script accepting `--model` and `--image` arguments and outputting JSON prediction and class probabilities.

---

## 2. Tech Stack, Languages, Models & Algorithms

| Layer | Technologies & Libraries | Primary Files |
| :--- | :--- | :--- |
| **Languages** | Python 3.12, JavaScript (ES Modules / JSX), SQL (SQLite) | `backend/`, `ml/`, `frontend/` |
| **Frontend** | React `19.3.1`, Vite `8.4.0`, Tailwind CSS `4.3.5` (`@tailwindcss/vite`), Axios `1.22.0`, Recharts `3.11.3`, Lucide React `1.87.0` | `frontend/package.json`, `frontend/vite.config.js`, `frontend/src/` |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, `python-multipart` | `backend/app/main.py`, `backend/app/routes/inspection.py`, `backend/app/schemas/inspection.py` |
| **Database** | SQLite (`backend/inspection.db`) via SQLAlchemy 2.x ORM | `backend/app/database/db.py` |
| **Deep Learning** | PyTorch, Torchvision (`resnet18` with `nn.Linear(512, 2)`) | `backend/app/services/model.py`, `ml/predict.py` |
| **Image Processing & XAI** | OpenCV (`opencv-python-headless`), Pillow (`PIL.Image`), NumPy, custom Grad-CAM | `backend/app/services/preprocessing.py`, `backend/app/heatmap.py` |

### Deep Learning Models, Preprocessing & Explainability

- **Trained Model Checkpoints**:
  - `backend/models/body_model.pth` (for `'Screw Body'`)
  - `backend/models/head_model.pth` (for `'Screw Head'`)
  - Both `.pth` checkpoints store `model_state_dict` (122 keys, standard ResNet-18 with `fc.weight` shape `(2, 512)` and `fc.bias` shape `(2,)`), `class_to_idx` (`{'NG': 0, 'OK': 1}`), `image_size` (`224`), `mean` (`[0.485, 0.456, 0.406]`), and `std` (`[0.229, 0.224, 0.225]`).
- **Image Preprocessing** (`backend/app/services/preprocessing.py` & `backend/app/services/model.py`):
  - Decodes uploaded bytes with OpenCV (`cv2.imdecode(..., cv2.IMREAD_COLOR)`), converts **BGR → RGB** (`cv2.cvtColor`), wraps as a Pillow `Image`, and applies `build_model_transform`:
    1. `transforms.Resize((224, 224))`
    2. `transforms.ToTensor()` (scales pixel values to `[0, 1]`)
    3. `transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
- **Explainability Algorithm — Grad-CAM** (`backend/app/heatmap.py`):
  - `get_last_conv_layer(model)` locates the final `torch.nn.Conv2d` layer (`layer4[1].conv2` in ResNet-18).
  - Registers forward (`register_forward_hook`) and backward (`register_full_backward_hook`) hooks on that layer, executes a gradient-enabled forward pass (`requires_grad_(True)`), and runs `.backward()` from the raw logit of `target_class_idx` (`NG` class index `0`).
  - Global-average-pools the gradients (`grads.mean(dim=(2, 3))`), computes `F.relu((weights * acts).sum(dim=1, keepdim=True))`, min-max normalizes to `[0, 1]`, resizes to the original image dimensions `(w, h)`, applies `cv2.COLORMAP_JET`, and blends (`0.55 * original_bgr + 0.45 * heatmap_color`) into a PNG overlay.

---

## 3. End-to-End System Flow

1. **Frontend Upload & Selection** (`NewInspectionView.jsx` → `client.js`)
   - The user selects `'Screw Body'` or `'Screw Head'`, optionally enters batch name/notes, chooses one or more images, and clicks **Run AI Inspection**.
   - `inspectionApi.runInspection` sends `POST /api/inspections/predict` as `multipart/form-data` containing `files`, `inspection_type`, `batch_name`, and `notes`. Vite proxies `/api` and `/uploads` requests to `http://127.0.0.1:8000` (`frontend/vite.config.js`).
2. **Backend Validation & File Persistence** (`routes/inspection.py` → `services/preprocessing.py`)
   - `run_inspection` normalizes `inspection_type` via `normalize_inspection_type` (`config.py`).
   - Each file is validated (non-empty, ≤15 MB, allowed extension, valid OpenCV `cv2.imdecode`), converted to RGB Pillow `Image`, and saved to `backend/uploads/<uuid>.<ext>`.
3. **ResNet-18 Inference & Conditional Grad-CAM** (`services/model.py` → `heatmap.py`)
   - `model_service.predict` selects the loaded `LoadedModelEntry` (`body_model.pth` or `head_model.pth`), builds the `(1, 3, 224, 224)` normalized tensor, and runs `torch.softmax(logits, dim=1)` inside `torch.no_grad()`.
   - Assigns `"NG"` if `ng_prob >= ok_prob` else `"OK"`, setting `confidence` to the winning probability and `defect_score` to `ng_prob`.
   - When `prediction == "NG"`, `model_service.predict` converts `item.pil_image` to OpenCV BGR and calls `generate_defect_heatmap` using the exact preprocessed `tensor` and `target_class_idx=ng_idx`, returning a `data:image/png;base64,...` string.
4. **Heatmap Storage & SQLite Commit** (`routes/inspection.py` → `database/db.py`)
   - `run_inspection` creates an `InspectionBatch` record, Base64-decodes any generated heatmap into `backend/uploads/heatmap_<uuid>.png` (`heatmap_url = "/uploads/heatmap_<uuid>.png"`), inserts `InspectionItem` records, commits to `backend/inspection.db`, and returns `InspectionBatchDetailOut`.
5. **Result Rendering** (`App.jsx` → `InspectionResultsView.jsx`)
   - `App.jsx` stores the returned batch in `activeBatch`, switches `activeTab` to `'results'`, and refreshes dashboard statistics.
   - `InspectionResultsView` displays batch totals, OK/NG prediction cards (loading original images and heatmaps from FastAPI's `/uploads` static mount), confidence bars, and the side-by-side lightbox modal.

---

## 4. Bugs, Mismatches & Incomplete Features

### Grad-CAM & Preprocessing Findings
- **No tensor/normalization mismatch between prediction and Grad-CAM**: `model_service.predict` passes the exact normalized `(1, 3, 224, 224)` `tensor` into `generate_defect_heatmap`, and `original_bgr` is converted from RGB `pil_image`, so channels and normalization are consistent.
- **Grad-CAM integer quantization before resizing**: In `backend/app/heatmap.py` (line 58), `np.uint8(255 * cam)` casts the `7×7` CAM map to 8-bit integers *before* `cv2.resize(..., (w, h))`, instead of resizing the float32 `[0, 1]` array first and casting afterward.
- **Inference latency metric excludes Grad-CAM time**: In `backend/app/services/model.py` (lines 226–255), `elapsed_ms` is recorded *before* `generate_defect_heatmap()` executes, so `inference_time_ms` for `NG` items omits the second forward/backward pass, colormap blending, and PNG encoding overhead.
- **Redundant Base64 encode → decode roundtrip**: `generate_defect_heatmap` encodes the PNG overlay to a Base64 data URL, and `backend/app/routes/inspection.py` (lines 124–129) immediately Base64-decodes it back to bytes to write `heatmap_*.png` to disk.
- **Unverified training-vs-inference transforms**: `transforms.Resize((224, 224))` stretches non-square images without preserving aspect ratio or center-cropping. Because `ml/train.py` is empty (0 bytes) and `ml/notebooks/model_training.ipynb` is an empty **directory** rather than a notebook file, the original Colab training transforms cannot be verified in the repo.

### Concurrency, Error Handling & File Cleanup Bugs
- **CPU inference blocks the FastAPI async event loop**: `run_inspection` in `backend/app/routes/inspection.py` (line 44) is an `async def` endpoint executing synchronous PyTorch inference, Grad-CAM backpropagation, and disk writes directly on the event loop thread.
- **Shared model singleton hook mutation**: `generate_defect_heatmap` attaches forward/backward hooks and calls `model.zero_grad()` on the shared `entry.model` instance (`backend/app/heatmap.py` lines 30–46), which would cause race conditions if inference were parallelized across worker threads without synchronization.
- **Orphaned image files if `db.commit()` fails**: In `backend/app/routes/inspection.py` (lines 121–148), both original uploads and `heatmap_*.png` files are written to `backend/uploads/` before `db.commit()`, with no cleanup if database persistence raises an exception.
- **Frontend `selectedModelLoaded` defaults to `true` when offline**: In `frontend/src/components/NewInspectionView.jsx` (lines 155–156), if `modelStatus` failed to fetch because the backend is offline, `selectedModelLoaded` defaults to `true`, letting the user attempt submission instead of surfacing an offline warning upfront.

### Hardcoded Values, Stale Files & Missing Production Features
- **Outdated `README.md` & leftover dead code**:
  - `README.md` still describes the earlier single-model setup (`resnet18_fastener.pth`, `CLASS_NAMES`, Mock Mode) instead of the dual `body_model.pth` / `head_model.pth` setup and Grad-CAM heatmaps.
  - `backend/app/database/seed.py` is unused dead code from the earlier demo seeder.
  - `frontend/src/App.css`, `frontend/src/assets/{hero.png,react.svg,vite.svg}`, and `frontend/public/icons.svg` are unused Vite starter template files.
- **ML folder gaps**: `ml/dataset/` and `ml/evaluation/` are empty, `ml/train.py` is 0 bytes, `ml/notebooks/model_training.ipynb` is an empty directory instead of a notebook file, and `ml/predict.py` lacks Grad-CAM generation and `module.` state-dict prefix stripping.
- **Hardcoded configuration & limits**:
  - CORS `allow_origins` in `backend/app/main.py` (lines 32–37) hardcodes localhost ports `5173` and `4173`.
  - `frontend/src/components/NewInspectionView.jsx` (line 203) hardcodes `224×224` in the selector card label rather than reading `info.image_size` from `/api/model/status`.
  - Axios timeout in `frontend/src/api/client.js` (line 7) is hardcoded to `60000` ms, which large multi-image `.bmp` batches (~3.9 MB per image in `backend/uploads/`) could exceed when Grad-CAM runs on multiple NG detections.
- **Missing production & UX capabilities**:
  - **No URL routing**: `App.jsx` manages navigation via React state (`activeTab`), so browser Back/Forward navigation does not work and refreshing resets to Dashboard and clears `activeBatch`.
  - **No model-level analytics split**: `AnalyticsView.jsx` and `GET /api/analytics` aggregate all batches together without filtering or comparing **Screw Body** vs. **Screw Head** defect metrics.
  - **Missing QA workflow & testing features**: Decision threshold is fixed at `0.50` (`ng_prob >= ok_prob`), with no configurable threshold, CSV/PDF report export, automated test suite (`pytest` / Vitest), or authentication/RBAC.
