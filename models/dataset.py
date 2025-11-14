from sqlalchemy import Column, DateTime, JSON, String, Text
from sqlalchemy.sql import func

from database.db import Base


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String, primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    file_path = Column(Text, nullable=False)
    original_filename = Column(String(255), nullable=False)
    text_column = Column(String(128), nullable=False, default="text")
    source_type = Column(String(32), nullable=False, default="local")  # local | external
    source_details = Column(JSON, nullable=True)  # e.g. { "connection": "...", "table": "..." }
    created_at = Column(DateTime(timezone=True), server_default=func.now())