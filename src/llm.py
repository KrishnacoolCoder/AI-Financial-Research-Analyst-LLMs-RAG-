from __future__ import annotations

from openai import OpenAI


class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str):
        self.model = model
        self.enabled = bool(api_key)
        self.client = None
        if self.enabled:
            self.client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        if not self.enabled:
            raise RuntimeError(
                "LLM_API_KEY is missing. Add it to .env or configure a local "
                "OpenAI-compatible server such as Ollama."
            )
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""
