from fastapi import APIRouter, UploadFile, File, Form
from services.dataset_service import DatasetService

router = APIRouter()
service = DatasetService()


@router.get("")
async def list_datasets():
    return await service.list_datasets()


@router.post("")
async def upload_dataset(
    file: UploadFile = File(...),
    name: str = Form(...),
    description: str = Form(""),
    text_column: str = Form("text"),
):
    dataset = await service.save_dataset(file, name, description, text_column)
    return {
        "id": dataset.id,
        "name": dataset.name,
        "description": dataset.description,
        "text_column": dataset.text_column,
        "created_at": dataset.created_at.isoformat() if dataset.created_at else None,
        "original_filename": dataset.original_filename,
    }