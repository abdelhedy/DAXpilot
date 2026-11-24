"""One function to call any OpenAI-compatible LLM (Groq, Ollama...), with a disk cache.

List the models available with your key:  python -m src.llm --list-models
"""
import hashlib
import json
import os
import sys
import time

from openai import APIConnectionError, OpenAI, RateLimitError

from src.config import ROOT, load_settings

CACHE_DIR = ROOT / ".cache" / "llm"


def _client(cfg: dict) -> OpenAI:
    key = os.getenv(cfg.get("api_key_env") or "", "") or "not-needed"
    return OpenAI(base_url=cfg["base_url"], api_key=key)


def chat(messages: list[dict]) -> dict:
    """Returns {"text", "finish_reason", "prompt_tokens", "completion_tokens", "latency_s", "model", "cached"}."""
    cfg = load_settings()["llm"]
    payload = {
        "model": cfg["model"],
        "messages": messages,
        "temperature": cfg.get("temperature", 0),
        "max_tokens": cfg.get("max_tokens", 1500),
    }
    key = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    cache_file = CACHE_DIR / f"{key}.json"
    if cache_file.exists():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        return {**data, "cached": True}

    client = _client(cfg)
    for attempt in range(cfg.get("max_retries", 5)):
        try:
            start = time.perf_counter()
            resp = client.chat.completions.create(**payload)
            latency = time.perf_counter() - start
            break
        except (RateLimitError, APIConnectionError) as e:
            if "per day" in str(e):  # daily quota: retrying now is useless, answers so far are cached
                sys.exit(f"Daily quota of the LLM API reached, run again later (cached answers are kept).\n{e}")
            # Wait as long as the API asks (Retry-After header), at least 10s more at each attempt,
            # at most 2 minutes (token budgets refill gradually, the API often asks for too long)
            response = getattr(e, "response", None)
            retry_after = response.headers.get("retry-after") if response is not None else None
            wait = min(max(10 * (attempt + 1), float(retry_after or 0) + 1), 120)
            print(f"  {type(e).__name__}, retrying in {wait}s...")
            time.sleep(wait)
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
