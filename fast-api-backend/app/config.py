
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    # LLM
    gemini_api_key: str = ""
    llm_model: str = "gemini-3.7-flash"
    vision_model: str = "gemini-3.7-flash"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 1536

    # Remote Docling (IBM watsonx)
    docling_service_url: str = ""
    docling_service_api_key: str = ""
    docling_timeout: float = 600.0

    # Database: SQLite
    database_url: str = "sqlite:////data/app.db"

    # Qdrant Cloud
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "cogens_chunks"

    # Persistent Docker storage
    duckdb_path: str = "/data/financial.duckdb"
    upload_dir: str = "/data/uploads"
    assets_dir: str = "/data/assets"

    # Application
    cors_origins: str = "http://localhost:3000"
    max_upload_mb: int = 25
    max_sql_rows: int = 200

    # Feature switches
    enable_ocr: bool = True
    enable_vision: bool = True
    enable_rerank: bool = False
    enable_grounding_check: bool = True
    enable_tools: bool = True

    rerank_model: str = "BAAI/bge-reranker-base"


settings = Settings()
