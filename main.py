#!/usr/bin/env python3
"""CLI interativa para interação com modelos de IA via API."""

from __future__ import annotations

import argparse
import sys

from ai_interface import AIError, Message, create_model
from ai_interface.providers import PROVIDERS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interface para interação com modelos de IA via API"
    )
    parser.add_argument(
        "--provider",
        choices=sorted(PROVIDERS),
        default="openai",
        help="Provedor de IA (padrão: openai)",
    )
    parser.add_argument(
        "--model",
        help="Nome do modelo (usa o padrão do provedor se não especificado)",
    )
    parser.add_argument(
        "--api-key",
        help="Chave de API (ou use a variável de ambiente do provedor)",
    )
    parser.add_argument(
        "--prompt",
        help="Prompt único (modo não interativo)",
    )
    parser.add_argument(
        "--system",
        help="Prompt de sistema para contextualizar o modelo",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Ativar streaming de resposta",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Modo de chat interativo",
    )
    return parser.parse_args()


def run_single(args: argparse.Namespace) -> None:
    """Executa um prompt único e exibe a resposta."""
    kwargs = {}
    if args.api_key:
        kwargs["api_key"] = args.api_key
    if args.model:
        kwargs["model"] = args.model

    model = create_model(args.provider, **kwargs)
    print(f"[{model}]\n")

    if args.stream:
        messages = []
        if args.system:
            messages.append(Message(role="system", content=args.system))
        messages.append(Message(role="user", content=args.prompt))
        for token in model.stream(messages):
            print(token, end="", flush=True)
        print()
    else:
        if args.system:
            messages = [
                Message(role="system", content=args.system),
                Message(role="user", content=args.prompt),
            ]
            response = model.chat(messages)
        else:
            response = model.generate(args.prompt)
        print(response.content)
        if response.usage:
            print(f"\n[Tokens: {response.usage}]")


def run_interactive(args: argparse.Namespace) -> None:
    """Executa o modo de chat interativo."""
    kwargs = {}
    if args.api_key:
        kwargs["api_key"] = args.api_key
    if args.model:
        kwargs["model"] = args.model

    model = create_model(args.provider, **kwargs)
    conv = model.conversation(system_prompt=args.system)

    print(f"[{model}]")
    print("Digite 'sair' ou 'exit' para encerrar.\n")

    while True:
        try:
            user_input = input("Você: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEncerrando...")
            break

        if not user_input:
            continue
        if user_input.lower() in ("sair", "exit", "quit"):
            print("Até logo!")
            break

        if args.stream:
            print("IA: ", end="", flush=True)
            conv.messages.append(Message(role="user", content=user_input))
            full_response = []
            for token in model.stream(conv.messages):
                print(token, end="", flush=True)
                full_response.append(token)
            print()
            conv.messages.append(
                Message(role="assistant", content="".join(full_response))
            )
        else:
            response = conv.say(user_input)
            print(f"IA: {response}")
        print()


def main() -> None:
    args = parse_args()

    try:
        if args.interactive:
            run_interactive(args)
        elif args.prompt:
            run_single(args)
        else:
            print("Use --prompt para um prompt único ou --interactive para chat.")
            print("Execute com --help para ver todas as opções.")
            sys.exit(1)
    except AIError as e:
        print(f"Erro: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
