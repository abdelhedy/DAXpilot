"""Load settings and environment variables."""
import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    if os.getenv("NL2DAX_MODEL"):
        settings["llm"]["model"] = os.environ["NL2DAX_MODEL"]
    return settings


def run_name() -> str:
    """Folder name of the current LLM model, e.g. openai/gpt-oss-20b -> openai_gpt-oss-20b."""
    return re.sub(r"[^\w.-]", "_", load_settings()["llm"]["model"])


def path(key: str) -> Path:
    """Absolute path for an entry of the `paths` section."""
    return ROOT / load_settings()["paths"][key].format(run=run_name())


def load_yaml(key: str):
    with open(path(key), encoding="utf-8") as f:
        return yaml.safe_load(f)
