import json
import time

from training.base import Trainer, TrainingResult


class LSTMTrainer(Trainer):
    def train(self) -> TrainingResult:
        self._log("准备 LSTM 模型 (伪训练)")
        time.sleep(0.2)

        total_steps = int(self.context.training_params.get("epochs", 3))
        for step in range(total_steps):
            self._log(f"Step {step + 1}/{total_steps}: 前向 & 反向传播（模拟）")
            time.sleep(0.2)
            self._progress(15 + int((step + 1) / total_steps * 70))

        artifact_path = self.output_dir / "lstm_model.json"
        artifact_path.write_text(
            json.dumps(
                {
                    "model_type": "lstm",
                    "hidden_size": self.context.hyperparams.get("hidden_size", 256),
                    "layers": self.context.hyperparams.get("num_layers", 2),
                    "training_params": self.context.training_params,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return TrainingResult(
            artifact_path=artifact_path,
            metrics={"val_loss": 0.42},
            metadata={"simulation": True},
        )