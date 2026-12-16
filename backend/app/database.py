"""SQLAlchemy database configuration and ORM models for InspectAI (PostgreSQL / SQLite)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

from app.config import settings

connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


class Base(DeclarativeBase):
    pass


class InspectionRecord(Base):
    __tablename__ = "inspection_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    part_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    line_station: Mapped[str] = mapped_column(String(64), default="Line 3 - Station 3B")
    product_type: Mapped[str] = mapped_column(String(64), default="metal_plate")
    decision: Mapped[str] = mapped_column(String(16), index=True)  # PASS | REVIEW | REJECT
    defect_type: Mapped[str] = mapped_column(String(64), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    anomaly_score: Mapped[float] = mapped_column(Float)
    severity: Mapped[str] = mapped_column(String(16), default="NONE")
    regions_json: Mapped[str] = mapped_column(Text, default="[]")
    cv_metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    class_probs_json: Mapped[str] = mapped_column(Text, default="{}")
    original_url: Mapped[str] = mapped_column(String(256))
    heatmap_url: Mapped[str] = mapped_column(String(256))
    overlay_url: Mapped[str] = mapped_column(String(256))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
