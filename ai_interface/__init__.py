"""Interface unificada para interação com modelos de IA via API."""

from __future__ import annotations

from ai_interface.base import AIModel, Conversation
from ai_interface.exceptions import (
    AIError,
    APIConnectionError,
    AuthenticationError,
    InvalidRequestError,
    ModelNotFoundError,
    RateLimitError,
)
from ai_interface.models import AIResponse, Message
from ai_interface.providers import PROVIDERS, get_provider_class

__all__ = [
    "AIModel",
    "AIResponse",
    "AIError",
    "APIConnectionError",
    "AuthenticationError",
    "Conversation",
    "InvalidRequestError",
    "Message",
    "ModelNotFoundError",
    "PROVIDERS",
    "RateLimitError",
    "create_model",
]


def create_model(provider: str, **kwargs) -> AIModel:
    """Cria uma instância do modelo de IA pelo nome do provedor.

    Args:
        provider: Nome do provedor ("openai", "anthropic", "google").
        **kwargs: Argumentos passados ao construtor (api_key, model, etc.).

    Returns:
        Instância configurada do modelo.

    Exemplo:
        >>> model = create_model("openai", model="gpt-4o")
        >>> response = model.generate("Olá, mundo!")
    """
    cls = get_provider_class(provider)
    return cls(**kwargs)
