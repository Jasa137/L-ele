# AI Interface

Interface unificada em Python para interação com modelos de IA via API.

## Provedores Suportados

| Provedor | Variável de Ambiente | Modelo Padrão |
|----------|---------------------|---------------|
| OpenAI | `OPENAI_API_KEY` | `gpt-4o` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-4-20250514` |
| Google | `GOOGLE_API_KEY` | `gemini-2.0-flash` |

## Instalação

```bash
pip install -r requirements.txt
```

## Uso via Python

```python
from ai_interface import create_model

# Criar modelo
model = create_model("openai")

# Gerar texto
response = model.generate("Explique o que é machine learning.")
print(response.content)

# Chat com histórico
conv = model.conversation(system_prompt="Você é um assistente útil.")
print(conv.say("Olá!"))
print(conv.say("Qual foi minha última mensagem?"))

# Streaming
from ai_interface import Message
messages = [Message(role="user", content="Conte uma história curta.")]
for token in model.stream(messages):
    print(token, end="", flush=True)
```

## Uso via CLI

```bash
# Prompt único
python main.py --provider openai --prompt "Olá, mundo!"

# Chat interativo
python main.py --provider anthropic --interactive

# Com streaming
python main.py --provider google --interactive --stream

# Com modelo específico
python main.py --provider openai --model gpt-4o-mini --prompt "Olá!"

# Com prompt de sistema
python main.py --provider openai --system "Responda sempre em português" --interactive
```
