"""Thin wrapper around the Ollama python client. Requires `ollama serve`
running locally and the target model already pulled
(`ollama pull llama3.1:8b` or whatever you set in config.py)."""
import ollama
from ..config import settings


def call_llm(system_prompt: str, user_prompt: str, model: str | None = None) -> str:
    response = ollama.chat(
        model=model or settings.llm_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={
            "temperature": settings.llm_temperature,
            "num_predict": settings.llm_max_tokens,
        },
    )
    return response["message"]["content"]
