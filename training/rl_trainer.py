import json
import time

from training.base import Trainer, TrainingResult


class RLTrainer(Trainer):
    def train(self) -> TrainingResult:
        self._log("初始化强化学习环境 (模拟)")
        env_name = self.context.training_params.get("environment", "CartPole-v1")
        time.sleep(0.4)

        episodes = int(self.context.training_params.get("episodes", 10))
        for episode in range(episodes):
            self._log(f"Episode {episode + 1}/{episodes}: 收集轨迹与更新策略（模拟）")
            time.sleep(0.15)
            self._progress(20 + int((episode + 1) / episodes * 65))

        artifact_path = self.output_dir / "rl_policy.json"
        artifact_path.write_text(
            json.dumps(
                {
                    "model_type": "rl",
                    "environment": env_name,
                    "algorithm": self.context.training_params.get("algorithm", "PPO"),
                    "hyperparams": self.context.hyperparams,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self._progress(95)
        return TrainingResult(
            artifact_path=artifact_path,
            metrics={"average_reward": 195},
            metadata={"simulation": True},
        )