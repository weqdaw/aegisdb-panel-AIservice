from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from services.model_service import ModelService

router = APIRouter()
service = ModelService()


@router.get("")
async def list_models():
    return await service.list_models()


@router.get("/{model_id}")
async def get_model(model_id: str):
    model = await service.get_model(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="model not found")
    return model


@router.post("/upload")
async def upload_model(
    file: UploadFile = File(...),
    name: str = Form(...),
    model_type: str = Form("custom"),
    description: str = Form(""),
):
    return await service.upload_model(file, name, model_type, description)


@router.get("/{model_id}/download")
async def download_model(model_id: str):
    file_path = await service.get_model_file_path(model_id)
    if not file_path or not file_path.exists():
        raise HTTPException(status_code=404, detail="model artifact not found")
    return FileResponse(path=file_path, filename=file_path.name)