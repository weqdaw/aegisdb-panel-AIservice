from sqlalchemy import Column, DateTime, ForeignKey, JSON, String, Text
from sqlalchemy.sql import func

from database.db import Base


class TrainedModel(Base):
    __tablename__ = "trained_models"

    id = Column(String, primary_key=True)
    job_id = Column(String, ForeignKey("training_jobs.id"), nullable=True)
    dataset_id = Column(String, ForeignKey("datasets.id"), nullable=True)
    model_type = Column(String(32), nullable=False)
    name = Column(String(255), nullable=False)
    status = Column(String(32), nullable=False, default="available")
    artifact_path = Column(Text, nullable=False)
    config = Column(JSON, nullable=False, default={})
    training_params = Column(JSON, nullable=False, default={})
    metrics = Column(JSON, nullable=True)
    model_metadata = Column("metadata", JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())