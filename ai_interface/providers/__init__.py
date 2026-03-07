"""Registry de provedores de IA com lazy imports."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ai_interface.base import AIModel

PROVIDERS: dict[str, str] = {
    "openai": "ai_interface.providers.openai.OpenAIModel",
    "anthropic": "ai_interface.providers.anthropic.AnthropicModel",
    "google": "ai_interface.providers.google.GoogleModel",
}


def get_provider_class(name: str) -> type[AIModel]:
    """Retorna a classe do provedor pelo nome (com lazy import)."""
    if name not in PROVIDERS:
        available = ", ".join(sorted(PROVIDERS))
        raise ValueError(
            f"Provedor '{name}' não encontrado. Disponíveis: {available}"
        )

    module_path, class_name = PROVIDERS[name].rsplit(".", 1)
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, class_name)
