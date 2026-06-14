import argparse
import time

from openai import OpenAI

GREEN = "\033[32m"
RED = "\033[31m"
GREY = "\033[90m"
RESET = "\033[0m"

PROVIDERS = {
    "ollama": {"base_url": "http://localhost:11434/v1",
               "api_key": "ollama",
               "model": "qwen2.5-coder:7b"},
    "lmstudio": {"base_url": "http://localhost:1234/v1",
                 "api_key": "lm-studio",
                 "model": "mistral-7b-instruct-v0.2"},
}

def ask(question, provider="ollama", model=None):
    cfg = PROVIDERS[provider]
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=model or cfg["model"],
        messages=[{"role": "user", "content": question}],
    )
    duration = time.perf_counter() - start
    return response.choices[0].message.content, response.usage.completion_tokens, duration


def main():
    parser = argparse.ArgumentParser(description="Чат с LLM")
    parser.add_argument("--provider", choices=PROVIDERS.keys(), default="ollama",
                        help="Провайдер LLM (по умолчанию: ollama)")
    parser.add_argument("--model", default=None,
                        help="Модель провайдера")
    args = parser.parse_args()
    while True:
        question = input(f"{GREEN}Вы: {RESET}")
        response, tokens, duration = ask(question, provider=args.provider, model=args.model)
        print(f"{RED}Ассистент:{RESET} {response}")
        print(f"{GREY}{tokens} токенов за {duration:.2f} сек = {tokens / duration:.1f} ток/сек{RESET}\n")


if __name__ == "__main__":
    main()
