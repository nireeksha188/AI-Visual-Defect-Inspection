"""FastAPI routes for image inspection, history, dashboard KPIs, and analytics."""

from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func
from sqlalchemy.orm import Session, selectinload

from app.config import (
    DEFAULT_INSPECTION_TYPE,
    MAX_IMAGES_PER_BATCH,
    UPLOADS_DIR,
    normalize_inspection_type,
)
from app.database.db import InspectionBatch, InspectionItem, get_db
from app.schemas.inspection import (
    AnalyticsOut,
    BatchTrendPoint,
    ConfidenceBucketPoint,
    DashboardStatsOut,
    DistributionPoint,
    InspectionBatchDetailOut,
    InspectionBatchSummaryOut,
    ModelStatusOut,
)
from app.services.export import (
    build_batch_csv,
    build_batch_pdf,
    sanitize_export_filename,
)
from app.services.model import model_service
from app.services.preprocessing import ImageValidationError, validate_and_preprocess_image

router = APIRouter(tags=["Inspections"])


@router.get("/model/status", response_model=ModelStatusOut)
def get_model_status():
    """Return current PyTorch ResNet-18 status for Screw Body and Screw Head models."""
    return ModelStatusOut(**model_service.get_status())


@router.post("/model/reload", response_model=ModelStatusOut)
def reload_model():
    """Reload .pth weights from backend/models/ at runtime."""
    model_service.load_all_models()
    return ModelStatusOut(**model_service.get_status())


@router.post("/inspections/predict", response_model=InspectionBatchDetailOut)
async def run_inspection(
    files: List[UploadFile] = File(..., description="One or more fastener images to inspect"),
    inspection_type: str = Form(
        DEFAULT_INSPECTION_TYPE,
        description="Target component model: 'Screw Body' or 'Screw Head'",
    ),
    batch_name: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    """Upload one or multiple images, run real ResNet-18 inference, and persist to SQLite."""
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one image.")

    if len(files) > MAX_IMAGES_PER_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_IMAGES_PER_BATCH} images allowed per batch. You uploaded {len(files)}.",
        )

    try:
        canonical_type = normalize_inspection_type(inspection_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    preprocessed_items = []
    saved_paths = []

    try:
        for upload in files:
            content = await upload.read()
            item = validate_and_preprocess_image(
                file_bytes=content,
                original_filename=upload.filename or "fastener.jpg",
                save_to_disk=True,
            )
            preprocessed_items.append(item)
            saved_paths.append(item.saved_path)
    except ImageValidationError as exc:
        for path in saved_paths:
            if path.exists():
                path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        predictions = [
            await run_in_threadpool(model_service.predict, item, canonical_type)
            for item in preprocessed_items
        ]
    except RuntimeError as exc:
        for path in saved_paths:
            if path.exists():
                path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    total_images = len(predictions)
    ok_count = sum(1 for p in predictions if p.prediction == "OK")
    ng_count = total_images - ok_count
    defect_rate = round((ng_count / total_images) * 100.0, 2) if total_images else 0.0
    used_model_file = predictions[0].model_file

    clean_name = (batch_name or "").strip()
    if not clean_name:
        existing_count = db.query(func.count(InspectionBatch.id)).scalar() or 0
        prefix = f"{canonical_type} Batch" if total_images > 1 else canonical_type
        clean_name = f"{prefix} #{existing_count + 1:03d}"

    now = datetime.now(timezone.utc)
    heatmap_paths: List[Path] = []
    try:
        batch = InspectionBatch(
            batch_name=clean_name,
            inspection_type=canonical_type,
            model_file=used_model_file,
            created_at=now,
            total_images=total_images,
            ok_count=ok_count,
            ng_count=ng_count,
            defect_rate=defect_rate,
            model_mode="resnet18",
            notes=(notes or "").strip() or None,
        )
        db.add(batch)
        db.flush()

        for prep, pred in zip(preprocessed_items, predictions):
            heatmap_url: Optional[str] = None
            if pred.heatmap_bytes:
                heatmap_filename = f"heatmap_{Path(prep.stored_filename).stem}.png"
                heatmap_path = UPLOADS_DIR / heatmap_filename
                heatmap_path.write_bytes(pred.heatmap_bytes)
                heatmap_paths.append(heatmap_path)
                heatmap_url = f"/uploads/{heatmap_filename}"

            db_item = InspectionItem(
                batch_id=batch.id,
                filename=prep.original_filename,
                stored_filename=prep.stored_filename,
                image_url=prep.image_url,
                heatmap_url=heatmap_url,
                defect_region=pred.defect_region,
                hotspot_coverage_pct=pred.hotspot_coverage_pct,
                defect_label=pred.defect_label,
                defect_location=pred.defect_location,
                prediction=pred.prediction,
                confidence=pred.confidence,
                defect_score=pred.defect_score,
                is_mock=False,
                inference_time_ms=pred.inference_time_ms,
                image_width=prep.width,
                image_height=prep.height,
                created_at=now,
            )
            db.add(db_item)

        db.commit()
    except Exception as exc:
        db.rollback()
        for path in saved_paths + heatmap_paths:
            if path.exists():
                path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Failed to persist inspection batch to the database.",
        ) from exc

    created_batch = (
        db.query(InspectionBatch)
        .options(selectinload(InspectionBatch.items))
        .filter(InspectionBatch.id == batch.id)
        .first()
    )
    return created_batch


@router.get("/inspections", response_model=List[InspectionBatchSummaryOut])
def list_inspections(
    search: Optional[str] = Query(None, description="Filter by batch name"),
    filter_status: str = Query("all", description="all | has_defects | all_ok"),
    inspection_type: Optional[str] = Query(None, description="Optional: Screw Body | Screw Head"),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """List historical inspection batches stored in SQLite."""
    query = db.query(InspectionBatch)

    if search and search.strip():
        query = query.filter(InspectionBatch.batch_name.ilike(f"%{search.strip()}%"))

    if inspection_type and inspection_type.strip() and inspection_type.lower() != "all":
        try:
            canonical = normalize_inspection_type(inspection_type)
            query = query.filter(InspectionBatch.inspection_type == canonical)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if filter_status == "has_defects":
        query = query.filter(InspectionBatch.ng_count > 0)
    elif filter_status == "all_ok":
        query = query.filter(InspectionBatch.ng_count == 0)

    return (
        query.order_by(InspectionBatch.created_at.desc(), InspectionBatch.id.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get("/inspections/{batch_id}", response_model=InspectionBatchDetailOut)
def get_inspection_detail(batch_id: int, db: Session = Depends(get_db)):
    """Retrieve a single inspection batch and all individual image predictions."""
    batch = (
        db.query(InspectionBatch)
        .options(selectinload(InspectionBatch.items))
        .filter(InspectionBatch.id == batch_id)
        .first()
    )
    if not batch:
        raise HTTPException(status_code=404, detail=f"Inspection batch {batch_id} not found.")
    return batch


@router.get("/inspections/{batch_id}/export")
def export_inspection_batch(
    batch_id: int,
    format: str = Query("csv", description="Export format: csv or pdf"),
    db: Session = Depends(get_db),
):
    """Export an inspection batch summary and item results as CSV or PDF."""
    fmt = format.strip().lower()
    if fmt not in {"csv", "pdf"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported export format. Use 'csv' or 'pdf'.",
        )

    batch = (
        db.query(InspectionBatch)
        .options(selectinload(InspectionBatch.items))
        .filter(InspectionBatch.id == batch_id)
        .first()
    )
    if not batch:
        raise HTTPException(status_code=404, detail=f"Inspection batch {batch_id} not found.")

    filename = sanitize_export_filename(batch.batch_name, batch.id, fmt)
    if fmt == "csv":
        payload = build_batch_csv(batch)
        media_type = "text/csv; charset=utf-8"
    else:
        payload = build_batch_pdf(batch)
        media_type = "application/pdf"

    return Response(
        content=payload,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Access-Control-Expose-Headers": "Content-Disposition",
        },
    )


@router.delete("/inspections/{batch_id}")
def delete_inspection_batch(batch_id: int, db: Session = Depends(get_db)):
    """Delete an inspection batch and remove its stored image files."""
    batch = (
        db.query(InspectionBatch)
        .options(selectinload(InspectionBatch.items))
        .filter(InspectionBatch.id == batch_id)
        .first()
    )
    if not batch:
        raise HTTPException(status_code=404, detail=f"Inspection batch {batch_id} not found.")

    for item in batch.items:
        file_path = UPLOADS_DIR / item.stored_filename
        if file_path.exists():
            file_path.unlink(missing_ok=True)
        # <-- NEW: Also delete the saved heatmap file if it exists
        heatmap_path = UPLOADS_DIR / f"heatmap_{Path(item.stored_filename).stem}.png"
        if heatmap_path.exists():
            heatmap_path.unlink(missing_ok=True)
    db.delete(batch)
    db.commit()
    return {"deleted": True, "batch_id": batch_id}


@router.get("/dashboard", response_model=DashboardStatsOut)
def get_dashboard_stats(db: Session = Depends(get_db)):
    """Return aggregated quality control metrics and recent inspection activity."""
    total_batches = db.query(func.count(InspectionBatch.id)).scalar() or 0
    total_inspections = db.query(func.coalesce(func.sum(InspectionBatch.total_images), 0)).scalar() or 0
    accepted_products = db.query(func.coalesce(func.sum(InspectionBatch.ok_count), 0)).scalar() or 0
    defective_products = db.query(func.coalesce(func.sum(InspectionBatch.ng_count), 0)).scalar() or 0
    avg_conf = db.query(func.coalesce(func.avg(InspectionItem.confidence), 0.0)).scalar() or 0.0

    defect_pct = round((defective_products / total_inspections) * 100.0, 2) if total_inspections else 0.0
    ok_pct = round((accepted_products / total_inspections) * 100.0, 2) if total_inspections else 0.0

    recent_batches = (
        db.query(InspectionBatch)
        .order_by(InspectionBatch.created_at.desc(), InspectionBatch.id.desc())
        .limit(6)
        .all()
    )
    recent_items = (
        db.query(InspectionItem)
        .order_by(InspectionItem.created_at.desc(), InspectionItem.id.desc())
        .limit(8)
        .all()
    )

    return DashboardStatsOut(
        total_batches=int(total_batches),
        total_inspections=int(total_inspections),
        accepted_products=int(accepted_products),
        defective_products=int(defective_products),
        defect_percentage=defect_pct,
        ok_percentage=ok_pct,
        avg_confidence=round(float(avg_conf) * 100.0, 1),
        model_status=ModelStatusOut(**model_service.get_status()),
        recent_batches=recent_batches,
        recent_items=recent_items,
    )


@router.get("/analytics", response_model=AnalyticsOut)
def get_analytics(db: Session = Depends(get_db)):
    """Return OK vs NG distribution, batch trends, and confidence breakdown for charts."""
    total_inspections = db.query(func.coalesce(func.sum(InspectionBatch.total_images), 0)).scalar() or 0
    accepted_products = db.query(func.coalesce(func.sum(InspectionBatch.ok_count), 0)).scalar() or 0
    defective_products = db.query(func.coalesce(func.sum(InspectionBatch.ng_count), 0)).scalar() or 0
    avg_conf = db.query(func.coalesce(func.avg(InspectionItem.confidence), 0.0)).scalar() or 0.0
    avg_ms = db.query(func.coalesce(func.avg(InspectionItem.inference_time_ms), 0.0)).scalar() or 0.0

    defect_pct = round((defective_products / total_inspections) * 100.0, 2) if total_inspections else 0.0
    ok_pct = round((accepted_products / total_inspections) * 100.0, 2) if total_inspections else 0.0

    distribution = [
        DistributionPoint(name="OK (Acceptable)", value=int(accepted_products), percentage=ok_pct),
        DistributionPoint(name="NG (Defective)", value=int(defective_products), percentage=defect_pct),
    ]

    latest_batches = (
        db.query(InspectionBatch)
        .order_by(InspectionBatch.created_at.desc(), InspectionBatch.id.desc())
        .limit(15)
        .all()
    )
    batch_trends = [
        BatchTrendPoint(
            batch_id=b.id,
            batch_name=b.batch_name,
            date_label=b.created_at.strftime("%b %d %H:%M") if b.created_at else f"#{b.id}",
            total_images=b.total_images,
            ok_count=b.ok_count,
            ng_count=b.ng_count,
            defect_rate=b.defect_rate,
        )
        for b in reversed(latest_batches)
    ]

    items = db.query(InspectionItem.prediction, InspectionItem.confidence).all()
    bucket_defs = [
        ("< 70%", 0.0, 0.70),
        ("70–80%", 0.70, 0.80),
        ("80–90%", 0.80, 0.90),
        ("90–100%", 0.90, 1.01),
    ]
    confidence_buckets = []
    for label, low, high in bucket_defs:
        ok_in_bucket = sum(1 for pred, conf in items if pred == "OK" and low <= conf < high)
        ng_in_bucket = sum(1 for pred, conf in items if pred == "NG" and low <= conf < high)
        confidence_buckets.append(
            ConfidenceBucketPoint(
                bucket=label,
                ok_count=ok_in_bucket,
                ng_count=ng_in_bucket,
                total=ok_in_bucket + ng_in_bucket,
            )
        )

    return AnalyticsOut(
        total_inspections=int(total_inspections),
        accepted_products=int(accepted_products),
        defective_products=int(defective_products),
        defect_percentage=defect_pct,
        ok_percentage=ok_pct,
        avg_confidence=round(float(avg_conf) * 100.0, 1),
        avg_inference_ms=round(float(avg_ms), 2),
        distribution=distribution,
        batch_trends=batch_trends,
        confidence_buckets=confidence_buckets,
    )
