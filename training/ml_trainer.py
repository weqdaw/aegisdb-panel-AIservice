import json
import time
from pathlib import Path
from typing import Dict

from training.base import Trainer, TrainingResult


class MLTrainer(Trainer):
    def train(self) -> TrainingResult:
        self._log("初始化经典机器学习模型管线")
        time.sleep(0.2)

        epochs = int(self.context.training_params.get("epochs", 5))
        for epoch in range(epochs):
            self._log(f"Epoch {epoch + 1}/{epochs}: 拟合 & 评估（模拟）")
            time.sleep(0.1)
            self._progress(10 + int((epoch + 1) / epochs * 70))

        fake_metrics: Dict[str, float] = {
            "accuracy": 0.82,
            "f1": 0.78,
        }

        artifact_path = self.output_dir / "model.json"
        artifact_path.write_text(
            json.dumps(
                {
                    "model_type": "ml",
                    "hyperparams": self.context.hyperparams,
                    "training_params": self.context.training_params,
                    "notes": "此文件仅为占位示例",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self._progress(95)
        return TrainingResult(
            artifact_path=artifact_path,
            metrics=fake_metrics,
            metadata={"simulation": True},
        )