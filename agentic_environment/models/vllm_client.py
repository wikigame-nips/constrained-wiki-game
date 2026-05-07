"""
vLLM client with structured output support.

Supports:
- vLLM OpenAI-compatible API (local or remote)
- OpenAI API (for comparison)
- Anthropic API (for comparison)
"""

import os
import json
from typing import Optional, Union, Dict, Any
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from pydantic import BaseModel
import asyncio
from dotenv import load_dotenv
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from .schemas import NavigationStep
from ..prompts import build_system_prompt

# Load environment variables
load_dotenv()


class VLLMClient:
    """
    Unified client for vLLM and other LLM providers with structured output support.
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_retries: int = 3,
    ):
        """
        Initialize the LLM client.

        Args:
            provider: 'vllm', 'openai', or 'anthropic'
            model: Model name/identifier
            base_url: Base URL for API (for vLLM or custom endpoints)
            api_key: API key (if not set via environment)
            max_retries: Maximum number of retries for failed requests
        """
        self.provider = provider.lower()
        self.model = model
        self.max_retries = max_retries

        if self.provider in ["vllm", "openai"]:
            # vLLM and OpenAI use the same client (vLLM is OpenAI-compatible)
            self.client = AsyncOpenAI(
                api_key=api_key or os.getenv("OPENAI_API_KEY", "EMPTY"),
                base_url=base_url,  # For vLLM, set custom base_url
            )
        elif self.provider == "anthropic":
            self.client = AsyncAnthropic(
                api_key=api_key or os.getenv("ANTHROPIC_API_KEY")
            )
        else:
            raise ValueError(
                f"Unsupported provider: {provider}. Use 'vllm', 'openai', or 'anthropic'."
            )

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
        Get structured output from the LLM.

        Args:
            prompt: The prompt to send to the LLM
            response_schema: Pydantic model class for structured output
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            top_p: Top-p (nucleus) sampling parameter
            top_k: Top-k sampling parameter (not supported by OpenAI API, ignored)
            messages: Optional pre-built conversation history. When provided,
                      used as-is instead of building from prompt.

        Returns:
            Tuple of (parsed_response, metadata)
            - parsed_response: Instance of response_schema
            - metadata: Dict with 'tokens_used', 'model', etc.
        """
        if self.provider in ["vllm", "openai"]:
            return await self._get_openai_structured_output(
                prompt, response_schema, temperature, max_tokens, top_p, messages=messages
            )
        elif self.provider == "anthropic":
            return await self._get_anthropic_structured_output(
                prompt, response_schema, temperature, max_tokens, messages=messages
            )

    async def _get_openai_structured_output(
        self,
        prompt: str,
        response_schema: type[BaseModel],
        temperature: float,
        max_tokens: int,
        top_p: float = 0.9,
        messages: list[dict] | None = None,
    ) -> tuple[BaseModel, Dict[str, Any]]:
        """Get structured output using OpenAI/vLLM API."""

        if messages is not None:
            chat_messages = messages
        else:
            schema_json = response_schema.model_json_schema()
            system_prompt = build_system_prompt(schema_json)
            chat_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ]

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=chat_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                response_format={"type": "json_object"},  # JSON mode
            )

            content = response.choices[0].message.content
            parsed = response_schema.model_validate_json(content)

            metadata = {
                "tokens_used": response.usage.total_tokens if response.usage else None,
                "model": self.model,
                "provider": self.provider,
                "finish_reason": response.choices[0].finish_reason,
            }

            return parsed, metadata

        except Exception as e:
            print(f"Error in OpenAI/vLLM API call: {e}")
            raise

    async def _get_anthropic_structured_output(
        self,
        prompt: str,
        response_schema: type[BaseModel],
        temperature: float,
        max_tokens: int,
        messages: list[dict] | None = None,
    ) -> tuple[BaseModel, Dict[str, Any]]:
        """Get structured output using Anthropic API."""

        if messages is not None:
            # Extract system message if first message has role "system"
            if messages and messages[0].get("role") == "system":
                system_prompt = messages[0]["content"]
                chat_messages = messages[1:]
            else:
                system_prompt = ""
                chat_messages = messages
        else:
            schema_json = response_schema.model_json_schema()
            system_prompt = build_system_prompt(schema_json)
            chat_messages = [{"role": "user", "content": prompt}]

        try:
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system_prompt,
                messages=chat_messages,
            )

            content = response.content[0].text

            # Parse JSON from response
            # Anthropic may wrap JSON in markdown code blocks
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            parsed = response_schema.model_validate_json(content)

            metadata = {
                "tokens_used": response.usage.input_tokens + response.usage.output_tokens,
                "model": self.model,
                "provider": self.provider,
                "stop_reason": response.stop_reason,
            }

            return parsed, metadata

        except Exception as e:
            print(f"Error in Anthropic API call: {e}")
            raise

    async def close(self):
        """Close the client connection."""
        if hasattr(self.client, 'close'):
            await self.client.close()


# Convenience function for creating clients
def create_client(
    provider: str = "openai",
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> VLLMClient:
    """
    Create a VLLMClient with sensible defaults.

    Args:
        provider: 'vllm', 'openai', or 'anthropic'
        model: Model name (if None, uses defaults)
        base_url: Base URL for vLLM server

    Returns:
        Configured VLLMClient instance
    """
    # Default models for each provider
    default_models = {
        "openai": "gpt-4o-mini",
        "anthropic": "claude-3-5-haiku-20241022",
        "vllm": "meta-llama/Llama-3.1-8B-Instruct",  # Example
    }

    if model is None:
        model = default_models.get(provider, "gpt-4o-mini")

    return VLLMClient(provider=provider, model=model, base_url=base_url)
