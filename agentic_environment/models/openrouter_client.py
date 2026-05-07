"""
OpenRouter API client with structured output support.

OpenRouter provides access to multiple LLM providers through a unified API.
See: https://openrouter.ai/docs
"""

import os
import json
from typing import Optional, Dict, Any
from openai import AsyncOpenAI
from pydantic import BaseModel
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


class OpenRouterClient:
    """
    Client for OpenRouter API with structured output support.
    
    OpenRouter provides a unified interface to multiple LLM providers.
    Compatible with OpenAI API format.
    """

    def __init__(
        self,
        model: str = "openai/gpt-4o-mini",
        api_key: Optional[str] = None,
        site_url: Optional[str] = None,
        app_name: Optional[str] = None,
        max_retries: int = 3,
        reasoning: bool = False,
    ):
        """
        Initialize the OpenRouter client.

        Args:
            model: Model identifier (e.g., 'openai/gpt-4o-mini', 'anthropic/claude-3-5-haiku')
                  See https://openrouter.ai/models for available models
            api_key: OpenRouter API key (defaults to OPENROUTER_API_KEY env var)
            site_url: Your site URL (optional, for rankings)
            app_name: Your app name (optional, for rankings)
            max_retries: Maximum number of retries for failed requests
            reasoning: Enable reasoning/thinking traces for supported models
        """
        self.model = model
        self.max_retries = max_retries
        self.reasoning = reasoning
        
        # Extract provider from model name (e.g., "openai/gpt-4o-mini" -> "openai")
        if "/" in model:
            self.provider = model.split("/")[0]
        else:
            self.provider = "openrouter"
        
        # Get API key from parameter or environment
        api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OpenRouter API key is required. "
                "Set OPENROUTER_API_KEY environment variable or pass api_key parameter."
            )

        # OpenRouter uses OpenAI-compatible API
        self.client = AsyncOpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={
                "HTTP-Referer": site_url or os.getenv("SITE_URL", ""),
                "X-Title": app_name or os.getenv("APP_NAME", ""),
            }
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
        Get structured output from the LLM via OpenRouter.

        Args:
            prompt: The prompt to send to the LLM
            response_schema: Pydantic model class for structured output
            temperature: Sampling temperature
            max_tokens: Maximum tokens in response
            top_p: Top-p (nucleus) sampling parameter
            top_k: Top-k sampling parameter (supported by some OpenRouter providers)
            messages: Optional pre-built conversation history. When provided,
                      used as-is instead of building from prompt.

        Returns:
            Tuple of (parsed_response, metadata)
            - parsed_response: Instance of response_schema
            - metadata: Dict with 'tokens_used', 'model', etc.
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

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=chat_messages,
                temperature=temperature,
                # When reasoning is enabled, max_tokens must exceed the reasoning
                # budget so tokens remain for the actual response.
                max_tokens=max_tokens if not self.reasoning else 16384 + max_tokens,
                top_p=top_p,
                response_format={"type": "json_object"},  # JSON mode
                extra_body={
                    "top_k": top_k,
                    **({"reasoning": {"max_tokens": 16384}} if self.reasoning else {}),
                },
            )

            message = response.choices[0].message
            content = message.content

            # Check for empty or null content
            if not content:
                error_msg = f"Empty response from model {self.model}. "
                if response.choices[0].finish_reason:
                    error_msg += f"Finish reason: {response.choices[0].finish_reason}"
                if hasattr(response, 'error'):
                    error_msg += f" Error: {response.error}"
                raise ValueError(error_msg)

            # Strip markdown code blocks if present
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()

            parsed = response_schema.model_validate_json(content)

            # Extract reasoning trace if present
            thinking = getattr(message, "reasoning", None) or ""

            metadata = {
                "tokens_used": response.usage.total_tokens if response.usage else None,
                "input_tokens": response.usage.prompt_tokens if response.usage else None,
                "output_tokens": response.usage.completion_tokens if response.usage else None,
                "model": self.model,
                "provider": "openrouter",
                "finish_reason": response.choices[0].finish_reason,
                "thinking": thinking,
            }

            return parsed, metadata

        except Exception as e:
            print(f"Error in OpenRouter API call: {e}")
            raise

    async def close(self):
        """Close the client connection."""
        if hasattr(self.client, 'close'):
            await self.client.close()


def create_openrouter_client(
    model: str = "openai/gpt-4o-mini",
    api_key: Optional[str] = None,
    reasoning: bool = False,
) -> OpenRouterClient:
    """
    Create an OpenRouter client with sensible defaults.

    Args:
        model: Model identifier (see https://openrouter.ai/models)
               Examples:
               - 'openai/gpt-4o-mini' (default)
               - 'anthropic/claude-3-5-haiku'
               - 'meta-llama/llama-3.1-8b-instruct'
               - 'google/gemini-2.0-flash-exp'
        api_key: OpenRouter API key (optional if set in environment)
        reasoning: Enable reasoning/thinking traces for supported models

    Returns:
        Configured OpenRouterClient instance
    """
    return OpenRouterClient(model=model, api_key=api_key, reasoning=reasoning)
