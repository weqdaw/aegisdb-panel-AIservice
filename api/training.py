from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.training_service import TrainingService

router = APIRouter()
service = TrainingService()


class StartTrainingPayload(BaseModel):
    dataset_id: str = Field(..., alias="datasetId")
    model_type: str = Field(..., alias="modelType")
    model_name: str = Field(..., alias="modelName")
    hyperparams: Dict[str, Any] = Field(default_factory=dict)
    training_params: Dict[str, Any] = Field(default_factory=dict, alias="trainingParams")
    hardware: Dict[str, Any] = Field(default_factory=dict)
    data_augmentation: Dict[str, Any] = Field(default_factory=dict, alias="dataAugmentation")
    validation_split: int = Field(default=0, ge=0, le=50, alias="validationSplit")

    class Config:
        allow_population_by_field_name = True


@router.post("/train")
async def start_training(payload: StartTrainingPayload):
    try:
        job_id = await service.start_training(payload.dict(by_alias=False))
        return {"job_id": job_id}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/train/{job_id}")
async def get_training_status(job_id: str):
    status = await service.get_status(job_id)
    if not status:
        raise HTTPException(status_code=404, detail="job not found")
    return status