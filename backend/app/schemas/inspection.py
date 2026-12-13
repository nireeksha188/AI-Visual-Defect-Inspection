"""Pydantic schemas for inspection requests, responses, dashboard, and analytics."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict


class ModelStatusOut(BaseModel):
    """Current AI inference engine status across Screw Body and Screw Head models."""

    loaded: bool
    mode: str  # "resnet18" or "unavailable"
    model_path: str
    device: str
    class_names: List[str]
    message: str
    max_images_per_batch: int = 100
    models: Dict[str, Dict[str, Any]] = {}


class InspectionItemOut(BaseModel):
    """Single inspected image result."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    batch_id: int
    filename: str
    stored_filename: str
    image_url: str
    heatmap_url: Optional[str] = None  # <-- NEW
    defect_region: Optional[str] = None
    hotspot_coverage_pct: Optional[float] = None
    defect_label: Optional[str] = None
    defect_location: Optional[str] = None
    prediction: str
    confidence: float
    defect_score: float
    is_mock: bool
    inference_time_ms: float
    image_width: int
    image_height: int
    created_at: datetime


class InspectionBatchSummaryOut(BaseModel):
    """Batch-level summary without nested items (used in history & dashboard)."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    batch_name: str
    inspection_type: str
    model_file: str
    created_at: datetime
    total_images: int
    ok_count: int
    ng_count: int
    defect_rate: float
    model_mode: str
    notes: Optional[str] = None


class InspectionBatchDetailOut(InspectionBatchSummaryOut):
    """Full batch inspection result including individual item predictions."""

    items: List[InspectionItemOut] = []


class DashboardStatsOut(BaseModel):
    """Aggregated KPIs and recent activity for the main dashboard."""

    total_batches: int
    total_inspections: int
    accepted_products: int
    defective_products: int
    defect_percentage: float
    ok_percentage: float
    avg_confidence: float
    model_status: ModelStatusOut
    recent_batches: List[InspectionBatchSummaryOut]
    recent_items: List[InspectionItemOut]


class DistributionPoint(BaseModel):
    """Chart data point for OK vs NG distribution."""

    name: str
    value: int
    percentage: float


class BatchTrendPoint(BaseModel):
    """Chart data point for per-batch inspection breakdown."""

    batch_id: int
    batch_name: str
    date_label: str
    total_images: int
    ok_count: int
    ng_count: int
    defect_rate: float


class ConfidenceBucketPoint(BaseModel):
    """Chart data point for prediction confidence histogram."""

    bucket: str
    ok_count: int
    ng_count: int
    total: int


class AnalyticsOut(BaseModel):
    """Structured datasets for Recharts visualizations."""

    total_inspections: int
    accepted_products: int
    defective_products: int
    defect_percentage: float
    ok_percentage: float
    avg_confidence: float
    avg_inference_ms: float
    distribution: List[DistributionPoint]
    batch_trends: List[BatchTrendPoint]
    confidence_buckets: List[ConfidenceBucketPoint]
