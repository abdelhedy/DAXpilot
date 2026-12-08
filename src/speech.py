"""Speech recognition: a spoken question (audio) -> text, with Whisper.

Whisper is an encoder-decoder (Seq2Seq) Transformer trained on 680k hours of audio. It runs on Groq's
API (same key as the LLM), so nothing heavy is installed locally.

  transcribe(audio)                -> text in the spoken language (speech recognition)
  transcribe(audio, translate=True) -> English text, whatever the spoken language (speech translation).
                                      Useful because the NLP layer (spaCy, BM25, embeddings) works in English.

Test with a recorded file:  python -m src.speech question.wav [--translate]
"""
import os
import sys
import time

from openai import OpenAI

from src.config import load_settings

DEFAULTS = {
    "transcribe_model": "whisper-large-v3-turbo",  # fast, transcription only
    "translate_model": "whisper-large-v3",         # the only Groq model that translates to English
    "language": "",                                # "" = detected automatically, or e.g. "en", "fr"
    # Domain words given to Whisper as context: helps it spell names it would otherwise mishear
    "prompt": "Power BI, DAX, revenue, sales territory, product category, fiscal year, AdventureWorks",
}


def settings() -> dict:
    return {**DEFAULTS, **(load_settings().get("speech") or {})}


def _client() -> OpenAI:
    llm = load_settings()["llm"]
    s = settings()
    base_url = s.get("base_url") or llm["base_url"]
    key = os.getenv(s.get("api_key_env") or llm.get("api_key_env") or "", "") or "not-needed"
    return OpenAI(base_url=base_url, api_key=key)


def transcribe(audio: bytes, filename: str = "question.wav", translate: bool = False,
               language: str | None = None) -> dict:
    """Returns {"text", "model", "latency_s", "task"}. `audio`: wav/mp3/m4a/webm/ogg bytes (max 25 MB)."""
    s = settings()
    client = _client()
    start = time.perf_counter()
    if translate:
        model = s["translate_model"]
        resp = client.audio.translations.create(model=model, file=(filename, audio), prompt=s["prompt"],
                                                temperature=0)
    else:
        model = s["transcribe_model"]
        lang = s["language"] if language is None else language
        extra = {"language": lang} if lang else {}
        resp = client.audio.transcriptions.create(model=model, file=(filename, audio), prompt=s["prompt"],
                                                  temperature=0, **extra)
    text = (getattr(resp, "text", None) or str(resp)).strip()
    return {"text": text, "model": model, "latency_s": round(time.perf_counter() - start, 2),
            "task": "translate" if translate else "transcribe"}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m src.speech <audio file> [--translate]")
    with open(sys.argv[1], "rb") as f:
        print(transcribe(f.read(), os.path.basename(sys.argv[1]), translate="--translate" in sys.argv))
