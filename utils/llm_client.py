import json
import re
import logging
from typing import Dict, List, Optional

from openai import OpenAI
from config import config

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(
        self,
        base_url: str = None,
        model: str = None,
        timeout: int = None,
    ):
        self.base_url = base_url or config.VLLM_TEXT_URL
        self.model = model or config.TEXT_MODEL
        self.timeout = timeout or config.TIMEOUT
        self._client = OpenAI(
            base_url=self.base_url,
            api_key="empty",
            timeout=self.timeout,
        )

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        model = model or self.model
        temperature = temperature if temperature is not None else config.TEMPERATURE
        max_tokens = max_tokens or config.MAX_TOKENS

        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
    ) -> Dict:
        raw = self.chat(messages, model, temperature, max_tokens)
        return parse_json_response(raw)

    def vision_chat(
        self,
        text: str,
        image_urls: List[str],
        model: str = None,
        temperature: float = None,
        max_tokens: int = None,
    ) -> str:
        model = model or config.VISION_MODEL
        client = OpenAI(
            base_url=config.VLLM_VISION_URL,
            api_key="empty",
            timeout=self.timeout,
        )

        content = []
        for url in image_urls:
            content.append({"type": "image_url", "image_url": {"url": url}})
        content.append({"type": "text", "text": text})

        messages = [{"role": "user", "content": content}]

        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature or config.TEMPERATURE,
            max_tokens=max_tokens or config.MAX_TOKENS,
        )
        return response.choices[0].message.content


def parse_json_response(text: str) -> Dict:
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    json_pattern = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
    if json_pattern:
        try:
            return json.loads(json_pattern.group())
        except json.JSONDecodeError:
            pass

    code_block = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if code_block:
        try:
            return json.loads(code_block.group(1).strip())
        except json.JSONDecodeError:
            pass

    logger.warning("Failed to parse JSON from LLM response, returning raw text")
    return {"raw_response": text, "parse_error": True}


def get_text_client(model: str = None) -> LLMClient:
    return LLMClient(base_url=config.VLLM_TEXT_URL, model=model or config.TEXT_MODEL)


def get_analysis_client() -> LLMClient:
    return LLMClient(base_url=config.VLLM_ANALYSIS_URL, model=config.ANALYSIS_MODEL)
