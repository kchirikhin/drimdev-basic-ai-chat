import argparse

from openai import OpenAI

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
    response = client.chat.completions.create(
        model=model or cfg["model"],
        messages=[{"role": "user", "content": question}],
    )
    return response.choices[0].message.content


def main():
    parser = argparse.ArgumentParser(description="Чат с LLM")
    parser.add_argument("--provider", choices=PROVIDERS.keys(), default="ollama",
                        help="Провайдер LLM (по умолчанию: ollama)")
    parser.add_argument("--model", default=None,
                        help="Модель провайдера")
    args = parser.parse_args()
    while True:
        response = ask(input("Вы: "), provider=args.provider, model=args.model)
        print(f"Ассистент: {response}\n")


if __name__ == "__main__":
    main()
