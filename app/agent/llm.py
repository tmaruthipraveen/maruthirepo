from langchain_openai import ChatOpenAI

from app.config import Settings


class MissingAPIKeyError(RuntimeError):
    """Raised when OPENROUTER_API_KEY is not configured."""


def is_openrouter_configured(api_key: str) -> bool:
    """Return True when a non-placeholder OpenRouter API key is present."""
    cleaned = api_key.strip()
    return bool(cleaned) and cleaned != "your_openrouter_api_key_here"


def create_llm(settings: Settings) -> ChatOpenAI:
    """Instantiate the OpenRouter-backed ChatOpenAI client."""
    if not is_openrouter_configured(settings.openrouter_api_key):
        raise MissingAPIKeyError(
            "OPENROUTER_API_KEY is not set. Add it to your .env file or environment."
        )

    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
    )
