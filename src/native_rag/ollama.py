"""Ollama readiness checks and first-time setup (model pulls, server start)."""

from __future__ import annotations

import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, TextIO

from native_rag import ollama_start
from native_rag.paths import DEFAULT_CHAT_MODEL, DEFAULT_EMBED_MODEL

SETUP_HINT = "Run native-rag setup."
NOT_INSTALLED_MSG = "Ollama is not installed. Install it with `brew install ollama`."
DID_NOT_START_MSG = (
    "Ollama did not start. Open the Ollama app and run `native-rag setup` again."
)
READY_MSG = "Ollama is ready."

WAIT_ATTEMPTS = 30
WAIT_INTERVAL = 1.0  # seconds


class OllamaError(Exception):
    """User-facing Ollama problem; the message is safe to print as-is."""


@dataclass
class Deps:
    """Injectable side effects. Any field left as None uses the real thing."""

    look_path: Callable[[str], str] | None = None
    list: Callable[[], str] | None = None
    start: Callable[[], None] | None = None
    pull: Callable[[str, TextIO], None] | None = None
    sleep: Callable[[float], None] | None = None


def ready(deps: Deps | None = None, *models: str) -> None:
    deps = deps or Deps()
    try:
        _look_path(deps)("ollama")
        out = _list(deps)()
    except Exception:
        raise OllamaError(SETUP_HINT) from None
    for model in models:
        if not has_model(out, model):
            raise OllamaError(SETUP_HINT)


def has_model(list_output: str, name: str) -> bool:
    for line in list_output.split("\n"):
        fields = line.split()
        if not fields:
            continue
        installed = fields[0]
        if installed == name or installed.startswith(name + ":"):
            return True
    return False


def setup(stdout: TextIO, deps: Deps | None = None) -> None:
    deps = deps or Deps()
    try:
        _look_path(deps)("ollama")
    except Exception:
        raise OllamaError(NOT_INSTALLED_MSG) from None

    try:
        _list(deps)()
    except Exception:
        _start(deps)()
        _wait_until_ready(deps)

    for model in (DEFAULT_EMBED_MODEL, DEFAULT_CHAT_MODEL):
        try:
            _pull(deps)(model, stdout)
        except Exception:
            raise OllamaError(f"Could not pull model {model}.") from None
    print(READY_MSG, file=stdout)


def _wait_until_ready(deps: Deps) -> None:
    sleep_fn = deps.sleep or time.sleep
    for i in range(WAIT_ATTEMPTS):
        try:
            _list(deps)()
            return
        except Exception:
            pass
        if i == WAIT_ATTEMPTS - 1:
            break
        sleep_fn(WAIT_INTERVAL)
    raise OllamaError(DID_NOT_START_MSG)


def _look_path(deps: Deps) -> Callable[[str], str]:
    return deps.look_path or _default_look_path


def _list(deps: Deps) -> Callable[[], str]:
    return deps.list or _default_list


def _start(deps: Deps) -> Callable[[], None]:
    return deps.start or ollama_start.default_start


def _pull(deps: Deps) -> Callable[[str, TextIO], None]:
    return deps.pull or _default_pull


def _default_look_path(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise FileNotFoundError(name)
    return found


def _default_list() -> str:
    result = subprocess.run(
        ["ollama", "list"], capture_output=True, text=True, check=True
    )
    return result.stdout


def _default_pull(name: str, stdout: TextIO) -> None:
    # Stream `ollama pull` progress to the caller's writer as it arrives.
    proc = subprocess.Popen(
        ["ollama", "pull", name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert proc.stdout is not None
    while True:
        chunk = proc.stdout.read1(1024)  # type: ignore[attr-defined]
        if not chunk:
            break
        stdout.write(chunk.decode("utf-8", errors="replace"))
        stdout.flush()
    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
