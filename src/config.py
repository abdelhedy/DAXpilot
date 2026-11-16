"""Load settings and environment variables."""
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def load_settings() -> dict:
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """Absolute path for an entry of the `paths` section."""
    return ROOT / load_settings()["paths"][key]


def load_yaml(key: str):
    with open(path(key), encoding="utf-8") as f:
        return yaml.safe_load(f)
