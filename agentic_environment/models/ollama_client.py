"""
Ollama native API client with thinking model support.

Uses Ollama's native /api/chat endpoint instead of the OpenAI-compatible /v1 endpoint.
This is required for thinking models (e.g., Qwen3) where the /v1 endpoint returns
empty content and puts all output in a reasoning field.

The native API with think=True + format=json properly separates:
- Thinking output -> message.thinking
- Final JSON answer -> message.content
"""

import sys
import json
from typing import Optional, Dict, Any

import httpx
from pydantic import BaseModel
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from .schemas import NavigationStep
from ..prompts import build_system_prompt


class OllamaClient:
    """
    Client for Ollama's native API with thinking model support.
    """

    def __init__(
        self,
        model: str = "qwen3:4b",
        base_url: str = "http://localhost:11434",
        timeout: float = 600.0,
        stream: bool = False,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.provider = "ollama"
        self.stream = stream
        self._client = httpx.AsyncClient(timeout=timeout)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
    )
    async def get_structured_output(
        self,
        prompt: str,
        response_schema: type[BaseModel],
        temperature: float = 0.7,
        max_tokens: int = 500,
        top_p: float = 0.9,
        top_k: int = 50,
        messages: list[dict] | None = None,
    ) -> tuple[BaseModel, Dict[str, Any]]:
        """
        Get structured output from Ollama using the native /api/chat endpoint.

        Args:
            prompt: The prompt to send to the LLM
            response_schema: Pydantic model class for structured output
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            top_p: Top-p (nucleus) sampling parameter
            top_k: Top-k sampling parameter
            messages: Optional pre-built conversation history. When provided,
                      used as-is instead of building from prompt.

        Returns:
            Tuple of (parsed_response, metadata)
        """
        if messages is not None:
            chat_messages = messages
        else:
            schema_json = response_schema.model_json_schema()
            system_prompt = build_system_prompt(schema_json)
            chat_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]

        request_body = {
            "model": self.model,
            "messages": chat_messages,
            "stream": self.stream,
            "think": True,
            "format": "json",
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                # Thinking tokens count against num_predict in Ollama,
                # so we need a much larger budget than just the JSON output.
                "num_predict": 16384,
                "num_ctx": 8192,
                "repeat_penalty": 1.0,
            },
        }

        try:
            if self.stream:
                return await self._stream_response(request_body, response_schema)
            else:
                return await self._non_stream_response(request_body, response_schema)

        except httpx.HTTPStatusError as e:
            print(f"Error in Ollama API call (HTTP {e.response.status_code}): {e}")
            raise
        except Exception as e:
            print(f"Error in Ollama API call: {e}")
            raise

    async def _non_stream_response(
        self,
        request_body: dict,
        response_schema: type[BaseModel],
    ) -> tuple[BaseModel, Dict[str, Any]]:
        """Handle non-streaming response."""
        response = await self._client.post(
            f"{self.base_url}/api/chat",
            json=request_body,
        )
        response.raise_for_status()
        data = response.json()

        message = data.get("message", {})
        content = message.get("content", "")
        thinking = message.get("thinking", "")

        if not content:
            raise ValueError(
                f"Empty content from Ollama model {self.model}. "
                f"Response keys: {list(data.keys())}. "
                f"Message keys: {list(message.keys())}. "
                f"Thinking present: {bool(thinking)} ({len(thinking)} chars). "
                f"Done reason: {data.get('done_reason', 'N/A')}"
            )

        parsed = response_schema.model_validate_json(content)

        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)

        metadata = {
            "tokens_used": prompt_tokens + completion_tokens,
            "model": self.model,
            "provider": "ollama",
            "thinking": thinking,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

        return parsed, metadata

    async def _stream_response(
        self,
        request_body: dict,
        response_schema: type[BaseModel],
    ) -> tuple[BaseModel, Dict[str, Any]]:
        """Handle streaming response, printing tokens in real-time."""
        thinking_chunks = []
        content_chunks = []
        in_thinking = False
        in_content = False
        final_data = {}

        async with self._client.stream(
            "POST",
            f"{self.base_url}/api/chat",
            json=request_body,
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                chunk = json.loads(line)

                msg = chunk.get("message", {})
                thinking_text = msg.get("thinking", "")
                content_text = msg.get("content", "")

                if thinking_text:
                    if not in_thinking:
                        in_thinking = True
                        print("\n[THINKING] ", end="", flush=True)
                    print(thinking_text, end="", flush=True)
                    thinking_chunks.append(thinking_text)

                if content_text:
                    if in_thinking and not in_content:
                        in_thinking = False
                        in_content = True
                        print("\n[CONTENT]  ", end="", flush=True)
                    elif not in_content:
                        in_content = True
                        print("[CONTENT]  ", end="", flush=True)
                    print(content_text, end="", flush=True)
                    content_chunks.append(content_text)

                if chunk.get("done"):
                    final_data = chunk
                    print("", flush=True)  # newline after stream

        thinking = "".join(thinking_chunks)
        content = "".join(content_chunks)

        if not content:
            raise ValueError(
                f"Empty content from Ollama model {self.model} (streaming). "
                f"Thinking present: {bool(thinking)} ({len(thinking)} chars). "
                f"Done reason: {final_data.get('done_reason', 'N/A')}"
            )

        parsed = response_schema.model_validate_json(content)

        prompt_tokens = final_data.get("prompt_eval_count", 0)
        completion_tokens = final_data.get("eval_count", 0)

        metadata = {
            "tokens_used": prompt_tokens + completion_tokens,
            "model": self.model,
            "provider": "ollama",
            "thinking": thinking,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

        return parsed, metadata

    async def close(self):
        """Close the HTTP client."""
        await self._client.aclose()
