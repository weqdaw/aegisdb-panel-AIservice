from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, DeclarativeBase
from config import DATABASE_URL

engine = create_engine(
    DATABASE_URL,
    future=True,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)

class Base(DeclarativeBase):
    pass

def init_db() -> None:
    from models.dataset import Dataset  # noqa
    from models.training_job import TrainingJob  # noqa
    from models.embedding_model import EmbeddingModel  # noqa
    from models.trained_model import TrainedModel  # noqa
    Base.metadata.create_all(bind=engine)