import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Type

import numpy as np
from sentence_transformers import SentenceTransformer

from training.base import Trainer, TrainingContext, TrainingResult
from training.lstm_trainer import LSTMTrainer
from training.ml_trainer import MLTrainer
from training.rl_trainer import RLTrainer


class EmbeddingTrainer(Trainer):
    def train(self) -> TrainingResult:
        self._log("加载 SentenceTransformer 模型")
        model = SentenceTransformer(self.context.model_name)

        train_texts = self.context.train_texts
        if not train_texts:
            raise ValueError("训练文本为空")

        batch_size = int(self.context.training_params.get("batch_size", 16))
        embeddings: List[np.ndarray] = []

        self._progress(10)
        for start in range(0, len(train_texts), batch_size):
            batch = train_texts[start : start + batch_size]
            vectors = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
            embeddings.append(vectors)

            progress = 10 + int((start + len(batch)) / len(train_texts) * 70)
            self._progress(min(progress, 85))

        matrix = np.vstack(embeddings)
        temp_dir = self.output_dir / "tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)

        np.save(temp_dir / "embeddings.npy", matrix)
        (temp_dir / "sentences.json").write_text(
            json.dumps(train_texts, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        metadata: Dict[str, Any] = {
            "base_model": self.context.model_name,
            "num_records": len(train_texts),
            "vector_dim": int(matrix.shape[1]),
        }
        (temp_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        shutil.make_archive(str(self.output_dir / "model"), "zip", root_dir=temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

        artifact_path = self.output_dir / "model.zip"
        self._progress(95)

        return TrainingResult(
            artifact_path=artifact_path,
            metrics={"num_records": len(train_texts)},
            metadata=metadata,
        )


TRAINER_REGISTRY: Dict[str, Type[Trainer]] = {
    "embedding": EmbeddingTrainer,
    "ml": MLTrainer,
    "lstm": LSTMTrainer,
    "rl": RLTrainer,
}


def create_trainer(model_type: str, context: TrainingContext) -> Trainer:
    try:
        trainer_cls = TRAINER_REGISTRY[model_type.lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported model_type {model_type!r}") from exc
    return trainer_cls(context)


__all__ = ["EmbeddingTrainer", "TRAINER_REGISTRY", "create_trainer"]