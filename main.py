from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api import datasets, training, models
from database.db import init_db

app = FastAPI(title="AI Training Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(datasets.router, prefix="/datasets", tags=["datasets"])
app.include_router(training.router, prefix="/train", tags=["training"])
app.include_router(models.router, prefix="/models", tags=["models"])

@app.on_event("startup")
def on_startup() -> None:
    init_db()

@app.get("/")
def root():
    return {"status": "ok"}