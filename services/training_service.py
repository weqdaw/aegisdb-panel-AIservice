import asyncio
import json
import random
import uuid
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from sqlalchemy import select

from config import LOGS_DIR, MODELS_DIR
from database.db import SessionLocal
from models import Dataset, TrainingJob, TrainedModel
from training.base import HardwareOptions, TrainingContext
from training.factory import create_trainer
from training.utils import load_texts_from_file, train_val_split


class TrainingService:
    def __init__(self) -> None:
        self.session_factory = SessionLocal
        self._running_jobs: Dict[str, asyncio.Task] = {}

    async def start_training(self, payload: Dict[str, Any]) -> str:
        with self.session_factory() as session:
            dataset = session.get(Dataset, payload["dataset_id"])
            if not dataset:
                raise ValueError("dataset not found")

            job_id = str(uuid.uuid4())
            job = TrainingJob(
                id=job_id,
                dataset_id=dataset.id,
                model_type=payload["model_type"],
                model_name=payload["model_name"],
                status="queued",
                progress=0,
                logs="[]",
                hyperparams=payload.get("hyperparams", {}),
                training_params=payload.get("training_params", {}),
                hardware_options=payload.get("hardware", {}),
                data_augmentation=payload.get("data_augmentation") or {},
                validation_split=payload.get("validation_split", 0),
            )
            session.add(job)
            session.commit()

        task = asyncio.create_task(self._run_training(job_id))
        self._running_jobs[job_id] = task
        task.add_done_callback(lambda _: self._running_jobs.pop(job_id, None))
        return job_id

    async def get_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self.session_factory() as session:
            job = session.get(TrainingJob, job_id)
            if not job:
                return None
            return {
                "job_id": job.id,
                "status": job.status,
                "progress": job.progress,
                "logs": json.loads(job.logs or "[]"),
                "output_path": job.output_path,
            }

    async def _run_training(self, job_id: str) -> None:
        await self._update_job(job_id, status="running", progress=5, log="开始训练任务")
        try:
            job, dataset = self._get_job_and_dataset(job_id)
            texts = await asyncio.to_thread(load_texts_from_file, Path(dataset.file_path), dataset.text_column)
            if not texts:
                raise RuntimeError("数据集中没有可用的文本内容")

            await self._update_job(job_id, progress=10, log=f"加载到 {len(texts)} 条样本")
            train_texts, val_texts = train_val_split(texts, job.validation_split)

            context = TrainingContext(
                dataset_id=dataset.id,
                job_id=job.id,
                model_name=job.model_name,
                base_output_dir=MODELS_DIR,
                logs_dir=LOGS_DIR,
                training_params=job.training_params,
                hyperparams=job.hyperparams,
                data_augmentation=job.data_augmentation or {},
                validation_split=job.validation_split / 100,
                hardware=HardwareOptions(**(job.hardware_options or {})),
                train_texts=train_texts,
                val_texts=val_texts,
                progress_callback=lambda p: asyncio.run(self._sync_update_progress(job_id, p)),
                log_callback=lambda msg: asyncio.run(self._sync_append_log(job_id, msg)),
            )

            trainer = create_trainer(job.model_type, context)
            result = await asyncio.to_thread(trainer.train)

            await self._update_job(
                job_id,
                status="completed",
                progress=100,
                log="训练完成",
                output_path=str(result.artifact_path),
            )

            with self.session_factory() as session:
                trained = TrainedModel(
                    id=str(uuid.uuid4()),
                    job_id=job.id,
                    dataset_id=dataset.id,
                    model_type=job.model_type,
                    name=f"{job.model_type}-{job.id[:8]}",
                    status="available",
                    artifact_path=str(result.artifact_path),
                    config=job.hyperparams,
                    training_params=job.training_params,
                    metrics=result.metrics,
                    model_metadata=result.metadata,
                )
                session.add(trained)
                session.commit()

        except Exception as exc:
            await self._update_job(job_id, status="failed", progress=100, log=f"任务失败: {exc}")

    def _get_job_and_dataset(self, job_id: str) -> Tuple[TrainingJob, Dataset]:
        with self.session_factory() as session:
            job_stmt = select(TrainingJob).where(TrainingJob.id == job_id)
            job = session.scalars(job_stmt).first()
            if not job:
                raise RuntimeError("job not found")
            dataset = session.get(Dataset, job.dataset_id)
            if not dataset:
                raise RuntimeError("dataset not found")
            return job, dataset

    async def _update_job(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress: Optional[int] = None,
        log: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> None:
        with self.session_factory() as session:
            job = session.get(TrainingJob, job_id)
            if not job:
                return
            if status:
                job.status = status
            if progress is not None:
                job.progress = max(0, min(progress, 100))
            if output_path:
                job.output_path = output_path
            if log:
                logs = json.loads(job.logs or "[]")
                logs.append(log)
                job.logs = json.dumps(logs, ensure_ascii=False)
            session.commit()

    async def _sync_append_log(self, job_id: str, message: str) -> None:
        await self._update_job(job_id, log=message)

    async def _sync_update_progress(self, job_id: str, progress: int) -> None:
        await self._update_job(job_id, progress=progress)