import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiofiles
from fastapi import UploadFile
from sqlalchemy import select

from config import DATASETS_DIR
from database.db import SessionLocal
from models import Dataset

class DatasetService:
    def __init__(self) -> None:
        self.session_factory = SessionLocal

    async def save_dataset(
        self,
        file: UploadFile,
        name: str,
        description: Optional[str],
        text_column: str = "text",
    ) -> Dataset:
        dataset_id = str(uuid.uuid4())
        suffix = Path(file.filename).suffix or ".txt"
        target_path = DATASETS_DIR / f"{dataset_id}{suffix}"

        async with aiofiles.open(target_path, "wb") as out_file:
            while chunk := await file.read(1024 * 1024):
                await out_file.write(chunk)

        metadata_path = target_path.with_suffix(".meta.json")
        async with aiofiles.open(metadata_path, "w", encoding="utf-8") as meta_fp:
            await meta_fp.write(json.dumps({"name": name, "text_column": text_column}, ensure_ascii=False))

        with self.session_factory() as session:
            dataset = Dataset(
                id=dataset_id,
                name=name,
                description=description,
                file_path=str(target_path),
                original_filename=file.filename,
                text_column=text_column or "text",
            )
            session.add(dataset)
            session.commit()
            session.refresh(dataset)
            return dataset

    async def list_datasets(self) -> List[Dict[str, Any]]:
        with self.session_factory() as session:
            stmt = select(Dataset).order_by(Dataset.created_at.desc())
            records = session.scalars(stmt).all()
            return [
                {
                    "id": record.id,
                    "name": record.name,
                    "description": record.description,
                    "text_column": record.text_column,
                    "created_at": record.created_at.isoformat() if record.created_at else None,
                    "original_filename": record.original_filename,
                }
                for record in records
            ]