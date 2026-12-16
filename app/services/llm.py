from langchain_groq import ChatGroq

from app.config import settings


def get_groq_llm(temperature: float = 0.0, model: str | None = None):
    """Return a direct Groq ChatGroq client with optional fallback key/model."""
    primary = ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model=model or settings.GROQ_MODEL,
        temperature=temperature,
        max_retries=2,
    )
    if settings.GROQ_FALLBACK_API_KEY:
        fallback = ChatGroq(
            api_key=settings.GROQ_FALLBACK_API_KEY,
            model=settings.GROQ_FALLBACK_MODEL,
            temperature=temperature,
            max_retries=1,
        )
        return primary.with_fallbacks([fallback])
    return primary
