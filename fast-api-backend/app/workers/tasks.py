"""v1 runs ingestion via FastAPI BackgroundTasks.
To move to Arq/Celery later, wrap run_ingestion here and enqueue it from the upload route."""
from ..ingest.pipeline import run_ingestion

__all__ = ["run_ingestion"]
