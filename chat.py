from openai import OpenAI

PROVIDERS = {
    "ollama": {"base_url": "http://localhost:11434/v1",
               "api_key": "ollama",
               "model": "qwen2.5-coder:7b"},
    "lmstudio": {"base_url": "http://localhost:1234/v1",
                 "api_key": "lm-studio",
                 "model": "имя-модели-из-LM-Studio"},
}

def ask(question, provider="ollama"):
    cfg = PROVIDERS[provider]
    client = OpenAI(base_url=cfg["base_url"], api_key=cfg["api_key"])
    response = client.chat.completions.create(
        model=cfg["model"],
        messages=[{"role": "user", "content": question}],
    )
    return response.choices[0].message.content

while True:
    response = ask(input("Вы: "))
    print(f"Ассистент: {response}\n")
