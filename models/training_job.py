from sqlalchemy import Column, DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from database.db import Base


class TrainingJob(Base):
    __tablename__ = "training_jobs"

    id = Column(String, primary_key=True)
    dataset_id = Column(String, ForeignKey("datasets.id"), nullable=False)
    model_type = Column(String(32), nullable=False)
    model_name = Column(String(255), nullable=False)
    status = Column(String(32), nullable=False, default="queued")
    progress = Column(Integer, nullable=False, default=0)
    logs = Column(Text, nullable=False, default="[]")
    output_path = Column(Text, nullable=True)
    hyperparams = Column(JSON, nullable=False, default={})
    training_params = Column(JSON, nullable=False, default={})
    hardware_options = Column(JSON, nullable=False, default={})
    data_augmentation = Column(JSON, nullable=True)
    validation_split = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    dataset = relationship("Dataset", backref="training_jobs")
    trained_model = relationship("TrainedModel", backref="job", uselist=False)