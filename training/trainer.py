import json
import shutil
from pathlib import Path
from typing import Callable, Iterable, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

class EmbeddingTrainer:
    def __init__(self, model_name: str, output_dir: Path, log_path: Path):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.output_dir = output_dir
        self.log_path = log_path

    def train(
        self,
        texts: List[str],
        epochs: int,
        batch_size: int,
        progress_callback: Optional[Callable[[int], None]] = None,
        log_callback: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._log("开始生成向量", log_callback)
        embeddings = self._bulk_encode(texts, batch_size, progress_callback)
        self._log("向量生成完成，开始保存模型", log_callback)
        self._save_artifacts(texts, embeddings)
        self._log("模型文件已保存", log_callback)
        if progress_callback:
            progress_callback(100)

    def _bulk_encode(
        self,
        texts: Iterable[str],
        batch_size: int,
        progress_callback: Optional[Callable[[int], None]] = None,
    ) -> np.ndarray:
        total = len(texts)
        if total == 0:
            raise ValueError("无法训练，文本数据为空")

        embeddings = []
        for idx in range(0, total, batch_size):
            batch = texts[idx : idx + batch_size]
            vectors = self.model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
            embeddings.append(vectors)
            if progress_callback:
                progress = int(20 + (idx + len(batch)) / total * 70)
                progress_callback(min(progress, 95))
        return np.vstack(embeddings)

    def _save_artifacts(self, texts: List[str], embeddings: np.ndarray) -> None:
        temp_dir = self.output_dir / "tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)

        np.save(temp_dir / "embeddings.npy", embeddings)
        (temp_dir / "sentences.json").write_text(json.dumps(texts, ensure_ascii=False, indent=2), encoding="utf-8")

        metadata = {
            "base_model": self.model_name,
            "num_records": len(texts),
            "vector_dim": embeddings.shape[1] if embeddings.size else 0,
        }
        (temp_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

        shutil.make_archive(str(self.output_dir / "model"), "zip", root_dir=temp_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)

    def _log(self, message: str, external_logger: Optional[Callable[[str], None]]) -> None:
        if external_logger:
            external_logger(message)
        with self.log_path.open("a", encoding="utf-8") as fp:
            fp.write(message + "\n")