from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    data_dir: str = "data/raw"
    chroma_dir: str = "data/chroma"
    collection: str = "docs"
    embed_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    llm_model: str = "llama3"

settings = Settings()