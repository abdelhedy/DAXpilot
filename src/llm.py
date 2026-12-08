"""One function to call any OpenAI-compatible LLM (Groq, Ollama...), with a disk cache.

List the models available with your key:  python -m src.llm --list-models
"""
import hashlib
import json
import os
import sys
import time

from openai import APIConnectionError, APIStatusError, BadRequestError, OpenAI, RateLimitError

from src.config import ROOT, load_settings

CACHE_DIR = ROOT / ".cache" / "llm"
# Optional hooks for interactive use (the web interface sets them):
#   on_wait(seconds, reason) is called before each wait caused by a rate limit,
#   max_total_wait caps the total time spent waiting for one call (None = no cap).
on_wait = None
max_total_wait = None


def _client(cfg: dict) -> OpenAI:
    key = os.getenv(cfg.get("api_key_env") or "", "") or "not-needed"
    return OpenAI(base_url=cfg["base_url"], api_key=key)


def chat(messages: list[dict], json_mode: bool | None = None) -> dict:
    """Returns {"text", "finish_reason", "prompt_tokens", "completion_tokens", "latency_s", "model", "cached"}.

    json_mode: ask the API for a JSON object (structured output). Defaults to llm.json_mode.
    If the provider rejects it for this model, the call is retried once without it.
    """
    cfg = load_settings()["llm"]
    if json_mode is None:
        json_mode = cfg.get("json_mode", False)
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": cfg.get("temperature", 0),
        "max_tokens": cfg.get("max_tokens", 1500),
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return {**data, "cached": True}

    client = _client(cfg)
    waited = 0.0
    for attempt in range(cfg.get("max_retries", 5)):
        try:
            start = time.perf_counter()
            resp = client.chat.completions.create(**payload)
            latency = time.perf_counter() - start
            break
        except BadRequestError as e:
            # JSON mode unsupported, or the model produced invalid JSON (Groq: json_validate_failed):
            # retry in plain mode, the parser also reads non-JSON answers
            if "response_format" not in payload:
                raise
            print(f"  JSON mode rejected ({str(e)[:80]}...), retrying without it")
            payload.pop("response_format")
            continue
        except (RateLimitError, APIConnectionError) as e:
            if "per day" in str(e):  # daily quota: retrying now is useless, answers so far are cached
                sys.exit(f"Daily quota of the LLM API reached, run again later (cached answers are kept).\n{e}")
            # Wait as long as the API asks (Retry-After header), at least 10s more at each attempt,
            # at most 2 minutes (token budgets refill gradually, the API often asks for too long)
            response = getattr(e, "response", None)
            retry_after = response.headers.get("retry-after") if response is not None else None
            wait = min(max(10 * (attempt + 1), float(retry_after or 0) + 1), 120)
            if max_total_wait is not None and waited + wait > max_total_wait:
                raise RuntimeError(f"LLM API busy (rate limit), gave up after waiting {waited:.0f}s") from e
            print(f"  {type(e).__name__}, retrying in {wait}s...")
            if on_wait is not None:
                on_wait(wait, type(e).__name__)
            time.sleep(wait)
            waited += wait
        # last: RateLimitError and BadRequestError are subclasses of APIStatusError
        except APIStatusError as e:
            # 413: the request (prompt + reserved max_tokens) exceeds the tokens-per-minute budget.
            # Reserve less room for the answer and retry (the cache key keeps the original settings).
            if e.status_code != 413 or payload["max_tokens"] <= 1024:
                raise
            payload["max_tokens"] = max(1024, int(payload["max_tokens"] * 0.6))
            print(f"  Request too large for the per-minute budget, retrying with max_tokens={payload['max_tokens']}")
            continue
    else:
        raise RuntimeError("LLM call failed after all retries")

    usage = resp.usage
    data = {
        "text": resp.choices[0].message.content or "",
        "finish_reason": resp.choices[0].finish_reason,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "latency_s": round(latency, 2),
        "model": cfg["model"],
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    time.sleep(cfg.get("pause_s", 0))
    return {**data, "cached": False}


if __name__ == "__main__":
    cfg = load_settings()["llm"]
    if "--list-models" in sys.argv:
        for m in _client(cfg).models.list().data:
            print(m.id)
    else:
        print(chat([{"role": "user", "content": "Say hello in one word."}]))
