"""Filesystem layout and config for Native RAG."""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass

DEFAULT_CHAT_MODEL = "llama3.2:3b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"

APP_NAME = "native-rag"


@dataclass(frozen=True)
class Paths:
    docs_dir: str
    db_dir: str
    config_path: str

    def notes_dir(self) -> str:
        return os.path.join(self.docs_dir, "apple-notes")


def from_home(home: str) -> Paths:
    return Paths(
        docs_dir=os.path.join(home, APP_NAME, "docs"),
        db_dir=os.path.join(home, APP_NAME, "database"),
        config_path=os.path.join(home, "." + APP_NAME, "config.toml"),
    )


@dataclass(frozen=True)
class Config:
    chat_model: str
    embed_model: str


def ensure_layout(paths: Paths) -> None:
    os.makedirs(paths.docs_dir, mode=0o755, exist_ok=True)
    os.makedirs(os.path.dirname(paths.config_path), mode=0o755, exist_ok=True)


def load_config(paths: Paths) -> Config:
    try:
        with open(paths.config_path, "rb") as fh:
            data = fh.read()
    except FileNotFoundError:
        return Config(DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL)

    parsed = tomllib.loads(data.decode("utf-8"))
    chat_model = parsed.get("chat_model") or DEFAULT_CHAT_MODEL
    embed_model = parsed.get("embed_model") or DEFAULT_EMBED_MODEL
    return Config(chat_model=str(chat_model), embed_model=str(embed_model))


def write_default_config(paths: Paths) -> None:
    if os.path.exists(paths.config_path):
        return
    _write_config(paths, Config(DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL))


def set_chat_model(paths: Paths, chat_model: str) -> None:
    config = load_config(paths)
    _write_config(paths, Config(chat_model=chat_model, embed_model=config.embed_model))


def _toml_string(value: str) -> str:
    # JSON string escapes (\" \\ \n \t \uXXXX ...) are valid TOML basic-string
    # escapes, so quotes and backslashes round-trip safely. DEL (0x7f) is the
    # one control character JSON leaves raw but TOML forbids.
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def _write_config(paths: Paths, config: Config) -> None:
    ensure_layout(paths)
    text = (
        f"chat_model = {_toml_string(config.chat_model)}\n"
        f"embed_model = {_toml_string(config.embed_model)}\n"
    )
    with open(paths.config_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(paths.config_path, 0o644)
