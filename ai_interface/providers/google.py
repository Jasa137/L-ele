from __future__ import annotations

from collections.abc import Generator

from ai_interface.base import AIModel
from ai_interface.exceptions import (
    APIConnectionError,
    AuthenticationError,
    InvalidRequestError,
    RateLimitError,
)
from ai_interface.models import AIResponse, Message


class GoogleModel(AIModel):
    """Implementação para modelos do Google (Gemini)."""

    def _get_env_var(self) -> str:
        return "GOOGLE_API_KEY"

    def _get_default_model(self) -> str:
        return "gemini-2.0-flash"

    def _init_client(self) -> None:
        import google.generativeai as genai

        self._genai = genai
        genai.configure(api_key=self.api_key)
        self._system_instruction: str | None = None
        self._rebuild_client()

    def _rebuild_client(self, system_instruction: str | None = None) -> None:
        """Reconstrói o cliente com uma nova instrução de sistema se necessário."""
        self._system_instruction = system_instruction
        kwargs = {"model_name": self.model}
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        self.client = self._genai.GenerativeModel(**kwargs)

    def _prepare_messages(
        self, messages: list[Message]
    ) -> tuple[str | None, list[dict]]:
        """Converte mensagens para o formato do Gemini e extrai system prompt."""
        system = None
        history = []
        for m in messages:
            if m.role == "system":
                system = m.content
            else:
                role = "model" if m.role == "assistant" else "user"
                history.append({"role": role, "parts": [m.content]})
        return system, history

    def _handle_error(self, e: Exception) -> None:
        """Mapeia exceções do Google para exceções unificadas."""
        from google.api_core import exceptions as google_exc

        if isinstance(e, google_exc.Unauthenticated):
            raise AuthenticationError(str(e)) from e
        if isinstance(e, google_exc.ResourceExhausted):
            raise RateLimitError(str(e)) from e
        if isinstance(e, google_exc.NotFound):
            raise InvalidRequestError(str(e)) from e
        if isinstance(e, google_exc.InvalidArgument):
            raise InvalidRequestError(str(e)) from e
        if isinstance(e, (google_exc.ServiceUnavailable, ConnectionError)):
            raise APIConnectionError(str(e)) from e
        raise

    def generate(self, prompt: str, **kwargs) -> AIResponse:
        messages = [Message(role="user", content=prompt)]
        return self.chat(messages, **kwargs)

    def chat(self, messages: list[Message], **kwargs) -> AIResponse:
        system, history = self._prepare_messages(messages)

        if system != self._system_instruction:
            self._rebuild_client(system)

        try:
            if len(history) == 1:
                response = self.client.generate_content(
                    history[0]["parts"][0], **kwargs
                )
            else:
                chat = self.client.start_chat(history=history[:-1])
                response = chat.send_message(history[-1]["parts"][0], **kwargs)
        except Exception as e:
            self._handle_error(e)

        usage = None
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            meta = response.usage_metadata
            usage = {
                "prompt_tokens": meta.prompt_token_count,
                "completion_tokens": meta.candidates_token_count,
                "total_tokens": meta.total_token_count,
            }

        return AIResponse(
            content=response.text,
            model=self.model,
            usage=usage,
            raw_response=response,
        )

    def stream(self, messages: list[Message], **kwargs) -> Generator[str, None, None]:
        system, history = self._prepare_messages(messages)

        if system != self._system_instruction:
            self._rebuild_client(system)

        try:
            if len(history) == 1:
                response = self.client.generate_content(
                    history[0]["parts"][0], stream=True, **kwargs
                )
            else:
                chat = self.client.start_chat(history=history[:-1])
                response = chat.send_message(
                    history[-1]["parts"][0], stream=True, **kwargs
                )
        except Exception as e:
            self._handle_error(e)

        for chunk in response:
            if chunk.text:
                yield chunk.text
