from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Message:
    """Representa uma mensagem em uma conversa."""

    role: str  # "user", "assistant", "system"
    content: str


@dataclass
class AIResponse:
    """Resposta normalizada de qualquer provedor de IA."""

    content: str
    model: str
    usage: dict[str, int] | None = None
    raw_response: Any = field(default=None, repr=False)
