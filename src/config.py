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
    if os.getenv("NL2DAX_SCOPE"):
        settings["model"]["scope"] = os.environ["NL2DAX_SCOPE"]
    return settings


def scope_suffix() -> str:
    """'' for the default (internet) scope, '_full' for the full model: keeps both sets of files apart."""
    scope = load_settings()["model"].get("scope", "internet")
    return "" if scope == "internet" else f"_{scope}"


def scope_settings() -> dict:
    """Name and table list of the current scope."""
    cfg = load_settings()["model"]
    return cfg["scopes"][cfg.get("scope", "internet")]


def run_name() -> str:
    """Folder name of the current LLM model, e.g. openai/gpt-oss-20b -> openai_gpt-oss-20b."""
    return re.sub(r"[^\w.-]", "_", load_settings()["llm"]["model"]) + scope_suffix()


def path(key: str) -> Path:
    """Absolute path for an entry of the `paths` section."""
    return ROOT / load_settings()["paths"][key].format(run=run_name(), scope=scope_suffix())


def load_yaml(key: str):
    with open(path(key), encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_questions() -> list[dict]:
    """Test questions of the current scope: data/questions.yaml, plus data/questions_full.yaml for the
    full model (a question with the same id, e.g. a refusal that became answerable, is replaced)."""
    questions = {q["id"]: q for q in load_yaml("questions")}
    if scope_suffix():
        extra = ROOT / "data" / f"questions{scope_suffix()}.yaml"
        if extra.exists():
            with open(extra, encoding="utf-8") as f:
                questions.update({q["id"]: q for q in yaml.safe_load(f)})
    return list(questions.values())
