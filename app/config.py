"""All settings in one place, read from environment variables / a .env file.

Change behaviour (models, chunk size, embedding size, retrieval depth) by
editing .env -- no code changes needed.
"""
from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Required secrets / connections ----------------------------------
    openai_api_key: str = Field(..., alias="OPENAI_API_KEY")
    supabase_url: str = Field(..., alias="SUPABASE_URL")
    supabase_service_key: str = Field(..., alias="SUPABASE_SERVICE_KEY")

    # --- Models ----------------------------------------------------------
    llm_model: str = Field("gpt-6-luna", alias="LLM_MODEL")
    embed_model: str = Field("text-embedding-3-small", alias="EMBED_MODEL")
    # text-embedding-3-small returns 1536 dims by default and can return
    # shorter vectors (phase 2: dimensionality reduction).
    embed_dim: int = Field(1536, alias="EMBED_DIM", ge=64, le=1536)

    # --- Paper selection (PubMed Central open access) --------------------
    ncbi_email: str = Field("", alias="NCBI_EMAIL")
    ncbi_api_key: str = Field("", alias="NCBI_API_KEY")
    # BOTH topics must be in the TITLE, so every paper is about diet and
    # Alzheimer's/dementia/cognitive decline (not just mentions them).
    pmc_query: str = Field(
        '(alzheimer*[ti] OR dementia[ti] OR "cognitive decline"[ti] OR '
        '"cognitive impairment"[ti] OR "cognitive function"[ti] OR "cognitive health"[ti]) AND '
        "(diet*[ti] OR nutrition*[ti] OR nutrient*[ti] OR food*[ti] OR vitamin*[ti] OR "
        "supplement*[ti] OR intake[ti] OR mediterranean[ti] OR omega-3[ti] OR polyphenol*[ti] OR "
        "micronutrient*[ti] OR eating[ti] OR fasting[ti] OR ketogenic[ti]) AND "
        "open access[filter]",
        alias="PMC_QUERY",
    )
    max_papers: int = Field(100, alias="MAX_PAPERS", ge=1)
    min_year: int = Field(2018, alias="MIN_YEAR")

    # --- Chunking (tokens counted with tiktoken) -------------------------
    chunk_tokens: int = Field(400, alias="CHUNK_TOKENS", ge=50)
    chunk_overlap: int = Field(60, alias="CHUNK_OVERLAP", ge=0)

    # --- Retrieval ------------------------------------------------------
    num_subqueries: int = Field(4, alias="NUM_SUBQUERIES", ge=1)
    dense_k: int = Field(5, alias="DENSE_K", ge=1)
    bm25_k: int = Field(5, alias="BM25_K", ge=1)
    per_query_top: int = Field(3, alias="PER_QUERY_TOP", ge=1)
    final_top: int = Field(7, alias="FINAL_TOP", ge=1)
    rrf_k: int = Field(60, alias="RRF_K", ge=1)

    # Reranking and source diversity
    rerank: bool = Field(True, alias="RERANK")                      # default; each request can override
    rerank_candidates: int = Field(20, alias="RERANK_CANDIDATES", ge=1)
    rerank_min_score: int = Field(2, alias="RERANK_MIN_SCORE", ge=0, le=10)  # drop chunks scored below this
    max_per_paper: int = Field(2, alias="MAX_PER_PAPER", ge=0)      # 0 = no limit

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_TOKENS")
        # Accept the URL as copied from Supabase's Data API page
        # ("https://<id>.supabase.co/rest/v1/"): the client adds /rest/v1 itself.
        url = self.supabase_url.strip().rstrip("/")
        if url.endswith("/rest/v1"):
            url = url[: -len("/rest/v1")]
        self.supabase_url = url
        return self

    # Names of the Supabase objects for the current embedding size, so
    # switching EMBED_DIM switches tables/functions automatically.
    @property
    def embeddings_table(self) -> str:
        return f"chunk_embeddings_{self.embed_dim}"

    @property
    def match_function(self) -> str:
        return f"match_chunks_{self.embed_dim}"


@lru_cache
def get_settings() -> Settings:
    """Load settings once. Raises a clear error listing any missing values."""
    return Settings()
