"""Structured-output LLM adapter.

The agent nodes only depend on this call signature:

    llm(messages, schema) -> (parsed_pydantic_object | None, error_message | None)

so the model provider can be swapped without touching the graph, and tests can
use a scripted fake. Messages are OpenAI-style dicts; images are sent as
base64 data URLs.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel


class StructuredLLM(Protocol):
    def __call__(self, messages: list[dict], schema: type[BaseModel]) -> tuple[BaseModel | None, str | None]: ...


def image_block(path: str | Path) -> dict:
    data = base64.b64encode(Path(path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


class OpenAIStructuredLLM:
    """Vision-capable OpenAI chat model via langchain-openai.

    PBA_MODEL         model name (required), e.g. the vision model you use day to day
    PBA_TEMPERATURE   optional; leave unset for models that do not accept it
    OPENAI_API_KEY    read by the OpenAI client
    """

    def __init__(self, model: str | None = None):
        from langchain_openai import ChatOpenAI

        model = model or os.environ.get("PBA_MODEL")
        if not model:
            raise RuntimeError("Set PBA_MODEL to a vision-capable OpenAI model name (see .env.example).")
        # The Responses API supports function tools (used for structured output) together with
        # reasoning; on some reasoning models /v1/chat/completions rejects that combination.
        use_responses = os.environ.get("PBA_USE_RESPONSES_API", "1").lower() not in ("0", "false", "no")
        kwargs = {"model": model, "use_responses_api": use_responses}
        if os.environ.get("PBA_TEMPERATURE"):
            kwargs["temperature"] = float(os.environ["PBA_TEMPERATURE"])
        if os.environ.get("PBA_REASONING_EFFORT"):
            kwargs["reasoning"] = {"effort": os.environ["PBA_REASONING_EFFORT"]}
        self.model_name = model
        try:
            self.chat = ChatOpenAI(**kwargs)
        except TypeError as exc:
            raise RuntimeError(
                "This langchain-openai version does not support the Responses API. "
                "Run: pip install -U 'langchain-openai>=0.3.9'"
            ) from exc

    def __call__(self, messages, schema):
        runnable = self.chat.with_structured_output(schema, method="function_calling", include_raw=True)
        out = runnable.invoke(messages)
        if out.get("parsing_error") is not None or out.get("parsed") is None:
            return None, f"could not parse a {schema.__name__}: {out.get('parsing_error')}"
        return out["parsed"], None
