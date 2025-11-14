from sqlalchemy import Column, DateTime, ForeignKey, String, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from database.db import Base

class EmbeddingModel(Base):
    __tablename__ = "embedding_models"

    id = Column(String, primary_key=True)
    job_id = Column(String, ForeignKey("training_jobs.id"), nullable=False)
    dataset_id = Column(String, ForeignKey("datasets.id"), nullable=False)
    name = Column(String(255), nullable=False)
    file_path = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="available")
    extra_metadata = Column("metadata", Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    job = relationship("TrainingJob", backref="embedding_model", uselist=False)
    dataset = relationship("Dataset")