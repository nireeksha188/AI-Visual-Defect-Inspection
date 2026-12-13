"""Seeds initial sample fastener inspection batches on first startup for demo readiness."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import BACKEND_DIR, UPLOADS_DIR
from app.database.db import InspectionBatch, InspectionItem

SEED_MARKER = BACKEND_DIR / ".demo_seeded"


def _draw_sample_fastener(filepath: Path, variant: str, defective: bool, seed: int) -> tuple[int, int]:
    """Generate a clean synthetic metal fastener image using OpenCV for sample demo batches."""
    w, h = 320, 240
    img = np.full((h, w, 3), 236, dtype=np.uint8)

    # Subtle industrial inspection surface grid
    for x in range(0, w, 32):
        cv2.line(img, (x, 0), (x, h), (224, 228, 234), 1)
    for y in range(0, h, 32):
        cv2.line(img, (0, y), (w, y), (224, 228, 234), 1)

    cx, cy = w // 2, h // 2
    metal_dark = (105, 112, 122)
    metal_mid = (158, 166, 176)
    metal_light = (198, 204, 212)

    if variant == "bolt":
        # Shaft + threads
        cv2.rectangle(img, (cx - 18, cy - 10), (cx + 95, cy + 16), metal_mid, -1)
        cv2.rectangle(img, (cx - 18, cy - 10), (cx + 95, cy + 16), metal_dark, 2)
        for tx in range(cx + 5, cx + 90, 9):
            cv2.line(img, (tx, cy - 10), (tx - 3, cy + 16), metal_dark, 2)
        # Hex head
        cv2.rectangle(img, (cx - 65, cy - 34), (cx - 18, cy + 40), metal_light, -1)
        cv2.rectangle(img, (cx - 65, cy - 34), (cx - 18, cy + 40), metal_dark, 2)
        cv2.line(img, (cx - 65, cy - 12), (cx - 18, cy - 12), metal_dark, 1)
        cv2.line(img, (cx - 65, cy + 18), (cx - 18, cy + 18), metal_dark, 1)
    elif variant == "nut":
        pts = np.array(
            [
                [cx - 56, cy],
                [cx - 28, cy - 48],
                [cx + 28, cy - 48],
                [cx + 56, cy],
                [cx + 28, cy + 48],
                [cx - 28, cy + 48],
            ],
            np.int32,
        )
        cv2.fillPoly(img, [pts], metal_light)
        cv2.polylines(img, [pts], True, metal_dark, 2)
        cv2.circle(img, (cx, cy), 26, (236, 236, 236), -1)
        cv2.circle(img, (cx, cy), 26, metal_dark, 2)
        cv2.circle(img, (cx, cy), 34, metal_mid, 1)
    else:  # washer
        cv2.circle(img, (cx, cy), 58, metal_light, -1)
        cv2.circle(img, (cx, cy), 58, metal_dark, 2)
        cv2.circle(img, (cx, cy), 26, (236, 236, 236), -1)
        cv2.circle(img, (cx, cy), 26, metal_dark, 2)

    if defective:
        # Draw visible surface crack / corrosion / chip defect
        if seed % 2 == 0:
            cv2.line(img, (cx - 22, cy - 26), (cx + 18, cy + 20), (45, 45, 195), 3)
            cv2.line(img, (cx + 4, cy + 3), (cx + 28, cy - 8), (45, 45, 195), 2)
        else:
            cv2.circle(img, (cx + 18, cy - 14), 11, (48, 62, 165), -1)
            cv2.circle(img, (cx + 18, cy - 14), 11, (30, 35, 110), 2)

    cv2.imwrite(str(filepath), img)
    return w, h


def seed_initial_demo_data(db: Session) -> None:
    """Populate realistic sample batches once so Dashboard/History/Analytics are immediately populated."""
    if SEED_MARKER.exists():
        return

    existing = db.query(func.count(InspectionBatch.id)).scalar() or 0
    if existing > 0:
        SEED_MARKER.write_text("existing\n", encoding="utf-8")
        return

    sample_batches = [
        {
            "batch_name": "M8 Hex Bolt — Lot #101 (Sample)",
            "hours_ago": 18,
            "notes": "Sample demonstration batch · Line 1 conveyor",
            "items": [
                ("bolt_m8_001.png", "bolt", "OK", 0.964, 18.2),
                ("bolt_m8_002.png", "bolt", "OK", 0.941, 17.5),
                ("bolt_m8_003.png", "bolt", "NG", 0.918, 19.1),
                ("bolt_m8_004.png", "bolt", "OK", 0.952, 16.9),
            ],
        },
        {
            "batch_name": "M10 Flange Nut — Lot #102 (Sample)",
            "hours_ago": 10,
            "notes": "Sample demonstration batch · Incoming QA",
            "items": [
                ("nut_m10_001.png", "nut", "OK", 0.973, 15.8),
                ("nut_m10_002.png", "nut", "OK", 0.935, 16.4),
                ("nut_m10_003.png", "nut", "OK", 0.949, 17.1),
                ("nut_m10_004.png", "nut", "OK", 0.961, 16.0),
            ],
        },
        {
            "batch_name": "Spring Washer — Lot #103 (Sample)",
            "hours_ago": 4,
            "notes": "Sample demonstration batch · Stamping check",
            "items": [
                ("washer_001.png", "washer", "OK", 0.912, 17.3),
                ("washer_002.png", "washer", "NG", 0.884, 18.6),
                ("washer_003.png", "washer", "NG", 0.927, 18.0),
                ("washer_004.png", "washer", "OK", 0.938, 16.7),
            ],
        },
        {
            "batch_name": "M12 Structural Bolt — Lot #104 (Sample)",
            "hours_ago": 1,
            "notes": "Sample demonstration batch · Final inspection",
            "items": [
                ("bolt_m12_001.png", "bolt", "OK", 0.971, 15.9),
                ("bolt_m12_002.png", "bolt", "OK", 0.956, 16.2),
                ("bolt_m12_003.png", "bolt", "OK", 0.944, 16.8),
                ("bolt_m12_004.png", "bolt", "OK", 0.968, 15.4),
            ],
        },
    ]

    now = datetime.now(timezone.utc)
    for b_idx, spec in enumerate(sample_batches):
        batch_time = now - timedelta(hours=spec["hours_ago"])
        items_spec = spec["items"]
        ok_count = sum(1 for _, _, pred, _, _ in items_spec if pred == "OK")
        ng_count = len(items_spec) - ok_count
        defect_rate = round((ng_count / len(items_spec)) * 100.0, 2)

        batch = InspectionBatch(
            batch_name=spec["batch_name"],
            created_at=batch_time,
            total_images=len(items_spec),
            ok_count=ok_count,
            ng_count=ng_count,
            defect_rate=defect_rate,
            model_mode="mock",
            notes=spec["notes"],
        )
        db.add(batch)
        db.flush()

        for i_idx, (fname, variant, pred, conf, ms) in enumerate(items_spec):
            stored_name = f"sample_b{b_idx}_{i_idx}_{fname}"
            fpath = UPLOADS_DIR / stored_name
            w, h = _draw_sample_fastener(
                fpath,
                variant=variant,
                defective=(pred == "NG"),
                seed=b_idx * 10 + i_idx,
            )
            defect_score = conf if pred == "NG" else round(1.0 - conf, 4)
            db.add(
                InspectionItem(
                    batch_id=batch.id,
                    filename=fname,
                    stored_filename=stored_name,
                    image_url=f"/uploads/{stored_name}",
                    prediction=pred,
                    confidence=conf,
                    defect_score=defect_score,
                    is_mock=True,
                    inference_time_ms=ms,
                    image_width=w,
                    image_height=h,
                    created_at=batch_time,
                )
            )

    db.commit()
    SEED_MARKER.write_text("seeded\n", encoding="utf-8")
