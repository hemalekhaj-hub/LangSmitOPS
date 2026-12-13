"""Central configuration. Values come from environment variables / the .env file."""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

# Loads .env into os.environ so LangSmith (which reads LANGSMITH_* directly
# from the environment) also picks the values up when running locally.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_base_url: str = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
    model_name: str = os.getenv("MODEL_NAME", "openai/gpt-4o-mini")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.4"))
    # The notebook used 300, which cut the final text off mid-sentence.
    max_tokens: int = int(os.getenv("LLM_MAX_TOKENS", "800"))

    # Quality loop
    quality_threshold: int = int(os.getenv("QUALITY_THRESHOLD", "6"))
    max_improvements: int = int(os.getenv("MAX_IMPROVEMENTS", "3"))
    # "llm" = the model scores the text, "random" = the notebook's simulated score
    quality_mode: str = os.getenv("QUALITY_MODE", "llm")


settings = Settings()
