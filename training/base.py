from __future__ import annotations

import abc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional


ProgressCallback = Callable[[int], None]
LogCallback = Callable[[str], None]


@dataclass
class HardwareOptions:
    use_gpu: bool = False
    gpu_device: Optional[str] = None


@dataclass
class TrainingContext:
    dataset_id: str
    job_id: str
    model_name: str
    base_output_dir: Path
    logs_dir: Path
    training_params: Dict[str, Any]
    hyperparams: Dict[str, Any]
    data_augmentation: Dict[str, Any]
    validation_split: float
    hardware: HardwareOptions
    train_texts: List[str]
    val_texts: List[str]
    progress_callback: Optional[ProgressCallback] = None
    log_callback: Optional[LogCallback] = None


@dataclass
class TrainingResult:
    artifact_path: Path
    metrics: Dict[str, Any]
    metadata: Dict[str, Any]


class Trainer(abc.ABC):
    def __init__(self, context: TrainingContext) -> None:
        self.context = context
        self.output_dir = context.base_output_dir / context.job_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _log(self, message: str) -> None:
        if self.context.log_callback:
            self.context.log_callback(message)
        (self.context.logs_dir / f"{self.context.job_id}.log").open("a", encoding="utf-8").write(message + "\n")

    def _progress(self, value: int) -> None:
        if self.context.progress_callback:
            self.context.progress_callback(value)

    @abc.abstractmethod
    def train(self) -> TrainingResult:
        ...