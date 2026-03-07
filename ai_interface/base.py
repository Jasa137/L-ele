from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Generator

from ai_interface.exceptions import AuthenticationError
from ai_interface.models import AIResponse, Message


class AIModel(ABC):
    """Classe abstrata base para interação com modelos de IA."""

    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.environ.get(self._get_env_var())
        if not self.api_key:
            raise AuthenticationError(
                f"API key não encontrada. Defina a variável de ambiente "
                f"{self._get_env_var()} ou passe api_key como parâmetro."
            )
        self.model = model or self._get_default_model()
        self._init_client()

    @abstractmethod
    def _get_env_var(self) -> str:
        """Retorna o nome da variável de ambiente para a chave de API."""

    @abstractmethod
    def _get_default_model(self) -> str:
        """Retorna o identificador do modelo padrão."""

    @abstractmethod
    def _init_client(self) -> None:
        """Inicializa o cliente da API do provedor."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> AIResponse:
        """Gera texto a partir de um prompt simples."""

    @abstractmethod
    def chat(self, messages: list[Message], **kwargs) -> AIResponse:
        """Envia uma conversa e retorna a resposta."""

    @abstractmethod
    def stream(self, messages: list[Message], **kwargs) -> Generator[str, None, None]:
        """Transmite a resposta token por token. Gera strings."""

    def conversation(self, system_prompt: str | None = None) -> Conversation:
        """Cria uma conversa interativa com histórico."""
        return Conversation(self, system_prompt)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model!r})"


class Conversation:
    """Helper que mantém o histórico de mensagens de uma conversa."""

    def __init__(self, model: AIModel, system_prompt: str | None = None):
        self.model = model
        self.messages: list[Message] = []
        if system_prompt:
            self.messages.append(Message(role="system", content=system_prompt))

    def say(self, text: str, **kwargs) -> str:
        """Envia uma mensagem e retorna a resposta do modelo."""
        self.messages.append(Message(role="user", content=text))
        response = self.model.chat(self.messages, **kwargs)
        self.messages.append(Message(role="assistant", content=response.content))
        return response.content

    def reset(self) -> None:
        """Limpa o histórico da conversa."""
        self.messages.clear()
