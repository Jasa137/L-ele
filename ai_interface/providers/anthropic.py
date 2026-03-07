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


class AnthropicModel(AIModel):
    """Implementação para modelos da Anthropic (Claude)."""

    def _get_env_var(self) -> str:
        return "ANTHROPIC_API_KEY"

    def _get_default_model(self) -> str:
        return "claude-sonnet-4-20250514"

    def _init_client(self) -> None:
        import anthropic

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(api_key=self.api_key)

    def _split_messages(
        self, messages: list[Message]
    ) -> tuple[str | None, list[dict[str, str]]]:
        """Separa a mensagem de sistema das demais (API Anthropic exige separação)."""
        system = None
        chat_messages = []
        for m in messages:
            if m.role == "system":
                system = m.content
            else:
                chat_messages.append({"role": m.role, "content": m.content})
        return system, chat_messages

    def generate(self, prompt: str, **kwargs) -> AIResponse:
        messages = [Message(role="user", content=prompt)]
        return self.chat(messages, **kwargs)

    def chat(self, messages: list[Message], **kwargs) -> AIResponse:
        system, formatted = self._split_messages(messages)
        kwargs.setdefault("max_tokens", 4096)

        call_kwargs = {"model": self.model, "messages": formatted, **kwargs}
        if system:
            call_kwargs["system"] = system

        try:
            response = self.client.messages.create(**call_kwargs)
        except self._anthropic.AuthenticationError as e:
            raise AuthenticationError(str(e)) from e
        except self._anthropic.RateLimitError as e:
            raise RateLimitError(str(e)) from e
        except self._anthropic.APIConnectionError as e:
            raise APIConnectionError(str(e)) from e
        except self._anthropic.BadRequestError as e:
            raise InvalidRequestError(str(e)) from e

        content = ""
        for block in response.content:
            if block.type == "text":
                content += block.text

        usage = {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        }

        return AIResponse(
            content=content,
            model=response.model,
            usage=usage,
            raw_response=response,
        )

    def stream(self, messages: list[Message], **kwargs) -> Generator[str, None, None]:
        system, formatted = self._split_messages(messages)
        kwargs.setdefault("max_tokens", 4096)

        call_kwargs = {"model": self.model, "messages": formatted, **kwargs}
        if system:
            call_kwargs["system"] = system

        try:
            with self.client.messages.stream(**call_kwargs) as stream:
                for text in stream.text_stream:
                    yield text
        except self._anthropic.AuthenticationError as e:
            raise AuthenticationError(str(e)) from e
        except self._anthropic.RateLimitError as e:
            raise RateLimitError(str(e)) from e
        except self._anthropic.APIConnectionError as e:
            raise APIConnectionError(str(e)) from e
        except self._anthropic.BadRequestError as e:
            raise InvalidRequestError(str(e)) from e
