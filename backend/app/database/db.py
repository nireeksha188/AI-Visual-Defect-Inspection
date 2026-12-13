"""SQLite database engine, session management, and ORM models."""

from datetime import datetime, timezone
from typing import Generator

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from app.config import DB_PATH

DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Base declarative class for SQLAlchemy ORM models."""


class InspectionBatch(Base):
    """Represents a single or multi-image inspection batch run."""

    __tablename__ = "inspection_batches"

    id = Column(Integer, primary_key=True, index=True)
    batch_name = Column(String(120), nullable=False)
    inspection_type = Column(String(32), default="Screw Body", nullable=False)
    model_file = Column(String(64), default="body_model.pth", nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    total_images = Column(Integer, default=0, nullable=False)
    ok_count = Column(Integer, default=0, nullable=False)
    ng_count = Column(Integer, default=0, nullable=False)
    defect_rate = Column(Float, default=0.0, nullable=False)
    model_mode = Column(String(32), default="resnet18", nullable=False)
    notes = Column(Text, nullable=True)

    items = relationship(
        "InspectionItem",
        back_populates="batch",
        cascade="all, delete-orphan",
        order_by="InspectionItem.id",
    )


class InspectionItem(Base):
    """Represents one inspected fastener image within a batch."""

    __tablename__ = "inspection_items"

    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(
        Integer,
        ForeignKey("inspection_batches.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    filename = Column(String(255), nullable=False)
    stored_filename = Column(String(255), nullable=False)
    image_url = Column(String(512), nullable=False)
    heatmap_url = Column(String(512), nullable=True)  # <-- NEW
    defect_region = Column(String(32), nullable=True)
    hotspot_coverage_pct = Column(Float, nullable=True)
    defect_label = Column(String(128), nullable=True)
    defect_location = Column(String(64), nullable=True)
    prediction = Column(String(16), nullable=False)  # "OK" or "NG"
    confidence = Column(Float, nullable=False)
    defect_score = Column(Float, nullable=False)
    is_mock = Column(Boolean, default=False, nullable=False)
    inference_time_ms = Column(Float, default=0.0, nullable=False)
    image_width = Column(Integer, default=0, nullable=False)
    image_height = Column(Integer, default=0, nullable=False)
    created_at = Column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


    batch = relationship("InspectionBatch", back_populates="items")


def init_db() -> None:
    """Create database tables if they do not exist and ensure new columns are present."""
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(inspection_batches)")).fetchall()
        }
        if "inspection_type" not in cols:
            conn.execute(
                text(
                    "ALTER TABLE inspection_batches "
                    "ADD COLUMN inspection_type VARCHAR(32) NOT NULL DEFAULT 'Screw Body'"
                )
            )
        if "model_file" not in cols:
            conn.execute(
                text(
                    "ALTER TABLE inspection_batches "
                    "ADD COLUMN model_file VARCHAR(64) NOT NULL DEFAULT 'body_model.pth'"
                )
            )

        # <-- NEW: Safely add heatmap_url column to existing inspection_items table
        item_cols = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(inspection_items)")).fetchall()
        }
        if "heatmap_url" not in item_cols:
            conn.execute(
                text("ALTER TABLE inspection_items ADD COLUMN heatmap_url VARCHAR(512)")
            )
        if "defect_region" not in item_cols:
            conn.execute(
                text("ALTER TABLE inspection_items ADD COLUMN defect_region VARCHAR(32)")
            )
        if "hotspot_coverage_pct" not in item_cols:
            conn.execute(
                text("ALTER TABLE inspection_items ADD COLUMN hotspot_coverage_pct FLOAT")
            )
        if "defect_label" not in item_cols:
            conn.execute(
                text("ALTER TABLE inspection_items ADD COLUMN defect_label VARCHAR(128)")
            )
        if "defect_location" not in item_cols:
            conn.execute(
                text("ALTER TABLE inspection_items ADD COLUMN defect_location VARCHAR(64)")
            )

def get_db() -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session for FastAPI endpoints."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
