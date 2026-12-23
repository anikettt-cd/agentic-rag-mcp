"""Thin wrapper over any OpenAI-compatible chat API (OpenAI, Gemini, Ollama...)."""
import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def client() -> OpenAI:
    return OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL") or None)


def model() -> str:
    name = os.getenv("LLM_MODEL")
    if not name:
        raise RuntimeError("Set LLM_MODEL in .env")
    return name


def parse_json(text: str) -> dict:
    """Models sometimes wrap JSON in prose or code fences; pull out the object."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object in model output: {text!r}")
    return json.loads(match.group())


def ask_json(system: str, user: str) -> dict:
    response = client().chat.completions.create(
        model=model(),
        messages=[
            {"role": "system", "content": system + " Reply with one JSON object only."},
            {"role": "user", "content": user},
        ],
    )
    return parse_json(response.choices[0].message.content)
