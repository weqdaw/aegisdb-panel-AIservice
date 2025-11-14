import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiofiles
from fastapi import UploadFile
from sqlalchemy import select

from config import MODELS_DIR
from database.db import SessionLocal
from models import TrainedModel


class ModelService:
    def __init__(self) -> None:
        self.session_factory = SessionLocal

    def _serialize_model(self, record: TrainedModel) -> Dict[str, Any]:
        return {
            "id": record.id,
            "name": record.name,
            "model_type": record.model_type,
            "status": record.status,
            "created_at": record.created_at.isoformat() if record.created_at else None,
            "download_url": f"/models/{record.id}/download",
            "artifact_path": record.artifact_path,
            "config": record.config,
            "training_params": record.training_params,
            "metrics": record.metrics,
            "metadata": record.model_metadata,
        }

    async def list_models(self) -> List[Dict[str, Any]]:
        with self.session_factory() as session:
            stmt = select(TrainedModel).order_by(TrainedModel.created_at.desc())
            records = session.scalars(stmt).all()
            return [self._serialize_model(record) for record in records]

    async def get_model(self, model_id: str) -> Optional[Dict[str, Any]]:
        with self.session_factory() as session:
            record = session.get(TrainedModel, model_id)
            if not record:
                return None
            return self._serialize_model(record)

    async def upload_model(
        self,
        file: UploadFile,
        name: str,
        model_type: str,
        description: Optional[str],
    ) -> Dict[str, Any]:
        model_id = str(uuid.uuid4())
        suffix = Path(file.filename).suffix or ".bin"
        target_path = MODELS_DIR / f"{model_id}{suffix}"

        async with aiofiles.open(target_path, "wb") as out_file:
            while chunk := await file.read(1024 * 1024):
                await out_file.write(chunk)

        with self.session_factory() as session:
            record = TrainedModel(
                id=model_id,
                job_id=None,
                dataset_id=None,
                model_type=model_type or "custom",
                name=name or file.filename,
                status="available",
                artifact_path=str(target_path),
                config={"source": "manual_upload"},
                training_params={},
                model_metadata={
                    "description": description or "",
                    "original_filename": file.filename,
                    "upload_type": "manual",
                },
                metrics=None,
            )
            session.add(record)
            session.commit()
            session.refresh(record)
            return self._serialize_model(record)

    async def get_model_file_path(self, model_id: str) -> Optional[Path]:
        with self.session_factory() as session:
            record = session.get(TrainedModel, model_id)
            if not record:
                return None
            if not record.artifact_path:
                return None
            return Path(record.artifact_path)