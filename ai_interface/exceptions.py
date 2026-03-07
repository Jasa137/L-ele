"""Exceções unificadas para todos os provedores de IA."""


class AIError(Exception):
    """Exceção base para erros da interface de IA."""


class AuthenticationError(AIError):
    """Chave de API inválida ou ausente."""


class RateLimitError(AIError):
    """Limite de requisições excedido."""


class ModelNotFoundError(AIError):
    """Modelo solicitado não existe."""


class APIConnectionError(AIError):
    """Falha de conexão com a API."""


class InvalidRequestError(AIError):
    """Requisição malformada ou parâmetros inválidos."""
