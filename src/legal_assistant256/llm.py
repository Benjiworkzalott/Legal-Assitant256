import logging
import time
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from .settings import Settings

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def complete_structured[T: BaseModel](
    client,
    model,
    system,
    user,
    schema: type[T],
    retries: int = 2,
    reasoning_effort: str | None = None,
):
    """Return a structured model from the LLM.

    Parameters
    ----------
    client: OpenAI
        The OpenAI client to use.
    model: str
        The name of the model to query.
    system: str
        The system prompt.
    user: str
        The user prompt.
    schema: type[T]
        The pydantic model class to validate the response against.
    retries: int, default 2
        How many times to retry on validation failure.
    reasoning_effort: str | None, default None
        Optional hint to the model to use more or less reasoning.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    meta = {
        "latency_s": 0.0,
        "tokens_in": 0,
        "tokens_out": 0,
        "attempts": 0,
    }
    extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
    for attempt in range(retries + 1):
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": schema.model_json_schema(),
                },
            },
            **extra,
        )
        raw = resp.choices[0].message.content or ""
        meta["latency_s"] += time.perf_counter() - t0
        if resp.usage:
            meta["tokens_in"] += resp.usage.prompt_tokens
            meta["tokens_out"] += resp.usage.completion_tokens
        meta["attempts"] = attempt + 1
        try:
            return schema.model_validate_json(raw), meta
        except ValidationError as e:
            log.warning(
                "attempt %d invalid (raw_len=%d, errors=%d)",
                attempt + 1,
                len(raw),
                e.error_count(),
            )
            # Append a corrective prompt to the conversation on a new line to keep each
            # dictionary on its own line and avoid line‑length violations.
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": f"Invalid JSON: {e}. Return corrected JSON only.",
                }
            )
    raise RuntimeError("No valid structured output after retries")


def make_client(settings: Settings) -> OpenAI:
    return OpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key.get_secret_value(),
        timeout=settings.llm_timeout_s,
    )
