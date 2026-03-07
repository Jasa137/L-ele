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


class OpenAIModel(AIModel):
    """Implementação para modelos da OpenAI (GPT-4o, GPT-4, etc.)."""

    def _get_env_var(self) -> str:
        return "OPENAI_API_KEY"

    def _get_default_model(self) -> str:
        return "gpt-4o"

    def _init_client(self) -> None:
        import openai

        self._openai = openai
        self.client = openai.OpenAI(api_key=self.api_key)

    def generate(self, prompt: str, **kwargs) -> AIResponse:
        messages = [Message(role="user", content=prompt)]
        return self.chat(messages, **kwargs)

    def chat(self, messages: list[Message], **kwargs) -> AIResponse:
        formatted = [{"role": m.role, "content": m.content} for m in messages]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=formatted,
                **kwargs,
            )
        except self._openai.AuthenticationError as e:
            raise AuthenticationError(str(e)) from e
        except self._openai.RateLimitError as e:
            raise RateLimitError(str(e)) from e
        except self._openai.APIConnectionError as e:
            raise APIConnectionError(str(e)) from e
        except self._openai.BadRequestError as e:
            raise InvalidRequestError(str(e)) from e

        choice = response.choices[0]
        usage = None
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return AIResponse(
            content=choice.message.content or "",
            model=response.model,
            usage=usage,
            raw_response=response,
        )

    def stream(self, messages: list[Message], **kwargs) -> Generator[str, None, None]:
        formatted = [{"role": m.role, "content": m.content} for m in messages]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=formatted,
                stream=True,
                **kwargs,
            )
        except self._openai.AuthenticationError as e:
            raise AuthenticationError(str(e)) from e
        except self._openai.RateLimitError as e:
            raise RateLimitError(str(e)) from e
        except self._openai.APIConnectionError as e:
            raise APIConnectionError(str(e)) from e
        except self._openai.BadRequestError as e:
            raise InvalidRequestError(str(e)) from e

        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
