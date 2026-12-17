from pydantic_settings import BaseSettings, SettingsConfigDict

# Human-readable titles. The "sections" chunker puts these in front of every chunk so that a chunk
# says which document it comes from.
DOC_TITLES = {
    "policy_a.pdf": "Niva Bupa ReAssure 2.0 health policy wording",
    "policy_b.pdf": "HDFC ERGO my:Optima Secure health policy wording",
    "irdai_circular_1.pdf": "IRDAI Master Circular on Health Insurance Business (29 May 2024)",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: str = ""
    llm_model: str = "llama-3.3-70b-versatile"
    embed_model: str = "BAAI/bge-small-en-v1.5"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str = ""
    collection: str = "policies"

    raw_dir: str = "data/raw"
    chunk_chars: int = 900
    chunk_overlap: int = 150
    top_k: int = 5

    # Step 2: reranker. Turn on with the environment variable RERANK=true
    rerank: bool = False
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_pool: int = 20   # how many candidates the dense search hands to the reranker

    # Step 3: answer prompt and speed. Turn on with the environment variables PROMPT_VERSION=v2 and
    # REASONING_EFFORT=low (the second one only affects gpt-oss models)
    prompt_version: str = "v1"
    reasoning_effort: str = ""

    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0


settings = Settings()