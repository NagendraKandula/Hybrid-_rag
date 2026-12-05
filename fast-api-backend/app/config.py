from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    gemini_api_key: str = ""
    llm_model: str = "gemini-3.7-flash"
    vision_model: str = "gemini-3.7-flash"
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 1536

    # Stores
    database_url: str = "sqlite:///./app.db"
    qdrant_url: str = "http://localhost:6333"      # ":memory:" works for tests
    qdrant_api_key: str = ""
    qdrant_collection: str = "cogens_chunks"
    duckdb_path: str = "./storage/financial.duckdb"
    upload_dir: str = "./storage/uploads"
    assets_dir: str = "./storage/assets"

    # App
    cors_origins: str = "http://localhost:3000"
    max_upload_mb: int = 25
    max_sql_rows: int = 200

    # Feature switches (turn off to save cost while developing)
    enable_ocr: bool = True              # Docling OCR for scanned pages
    enable_vision: bool = True           # chart understanding + vision-OCR fallback
    enable_rerank: bool = True           # cross-encoder reranker
    enable_grounding_check: bool = True  # verify answers against context
    rerank_model: str = "BAAI/bge-reranker-base"


settings = Settings()
