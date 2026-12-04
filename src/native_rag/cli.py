"""Command-line interface: setup, sync, q, model."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable, TextIO

from native_rag import notes, ollama, paths, rag

USAGE_TEXT = """usage: native-rag [-h] {setup,sync,q,model} ...

Ask questions over local documents and Apple Notes.

positional arguments:
  {setup,sync,q,model}

options:
  -h, --help  show this help message and exit
"""


class ModelPullError(Exception):
    """Raised when `ollama pull` fails; the message is safe to print."""


@dataclass
class Options:
    """Injectable seams. Anything left as None uses the real implementation."""

    home: str = ""
    stdout: TextIO | None = None
    stderr: TextIO | None = None
    sync_notes: Callable[[str, str], tuple[int, int]] | None = None
    pull_model: Callable[[str], None] | None = None
    ask: Callable[[str, str, str, str, str], tuple[str, list[str]]] | None = None
    setup: Callable[[TextIO], None] | None = None
    require_ready: Callable[[], None] | None = None


def main(args: list[str], opts: Options | None = None) -> int:
    opts = opts or Options()
    stdout = opts.stdout if opts.stdout is not None else sys.stdout
    stderr = opts.stderr if opts.stderr is not None else sys.stderr

    if len(args) == 1 and args[0] in ("-h", "--help"):
        stdout.write(USAGE_TEXT)
        return 0
    if len(args) == 0:
        stderr.write(USAGE_TEXT)
        return 2

    home = opts.home or os.path.expanduser("~")
    if home == "~":  # expanduser could not resolve a home directory
        print("Error: could not determine home directory", file=stderr)
        return 1
    p = paths.from_home(home)

    command = args[0]
    if command == "setup":
        if len(args) != 1:
            stderr.write(USAGE_TEXT)
            return 2
        return cmd_setup(p, stdout, stderr, opts)
    if command == "sync":
        if len(args) != 1:
            stderr.write(USAGE_TEXT)
            return 2
        return cmd_sync(p, stdout, stderr, opts)
    if command == "q":
        if len(args) < 2:
            stderr.write(USAGE_TEXT)
            return 2
        return cmd_question(p, " ".join(args[1:]), stdout, stderr, opts)
    if command == "model":
        return cmd_model(p, args[1:], stdout, stderr, opts)

    stderr.write(USAGE_TEXT)
    return 2


def cmd_setup(p: paths.Paths, stdout: TextIO, stderr: TextIO, opts: Options) -> int:
    try:
        paths.ensure_layout(p)
        paths.write_default_config(p)
        (opts.setup or _default_setup)(stdout)
    except Exception as exc:
        print(f"Error: {exc}", file=stderr)
        return 1
    return 0


def _default_setup(stdout: TextIO) -> None:
    ollama.setup(stdout, ollama.Deps())


def cmd_sync(p: paths.Paths, stdout: TextIO, stderr: TextIO, opts: Options) -> int:
    try:
        paths.ensure_layout(p)
        paths.write_default_config(p)
        config = paths.load_config(p)
        _require_ready(opts, config.embed_model)
        sync_fn = opts.sync_notes or _default_sync(p)
        exported, skipped = sync_fn(p.notes_dir(), p.db_dir)
    except Exception as exc:
        print(f"Error: {exc}", file=stderr)
        return 1
    print(f"Exported {exported} notes; skipped {skipped}; index rebuilt.", file=stdout)
    return 0


def _default_sync(p: paths.Paths) -> Callable[[str, str], tuple[int, int]]:
    def run(notes_dir: str, db_dir: str) -> tuple[int, int]:
        config = paths.load_config(p)
        return notes.sync(
            notes_dir,
            db_dir,
            lambda: notes.fetch_notes(sys.platform, run_command),
            lambda docs_dir, staging_db_dir: rag.rebuild(
                docs_dir, staging_db_dir, config.embed_model, None
            ),
        )

    return run


def cmd_question(
    p: paths.Paths, query: str, stdout: TextIO, stderr: TextIO, opts: Options
) -> int:
    try:
        config = paths.load_config(p)
        _require_ready(opts, config.embed_model, config.chat_model)
        ask = opts.ask or _default_ask
        answer, sources = ask(
            query, p.docs_dir, p.db_dir, config.embed_model, config.chat_model
        )
    except Exception as exc:
        print(f"Error: {exc}", file=stderr)
        return 1

    print(answer, file=stdout)
    if sources:
        print(file=stdout)
        print("Sources:", file=stdout)
        for source in sources:
            print(f"- {source}", file=stdout)
    return 0


def _default_ask(
    query: str, docs_dir: str, db_dir: str, embed_model: str, chat_model: str
) -> tuple[str, list[str]]:
    return rag.answer_question(
        query, docs_dir, db_dir, embed_model, chat_model, rag.AskDeps()
    )


def cmd_model(
    p: paths.Paths, args: list[str], stdout: TextIO, stderr: TextIO, opts: Options
) -> int:
    if len(args) == 0:
        try:
            config = paths.load_config(p)
        except Exception as exc:
            print(f"Error: {exc}", file=stderr)
            return 1
        print(config.chat_model, file=stdout)
        return 0
    if args[0] != "use" or len(args) != 2:
        stderr.write(USAGE_TEXT)
        return 2
    return cmd_model_use(p, args[1], stdout, stderr, opts)


def cmd_model_use(
    p: paths.Paths, name: str, stdout: TextIO, stderr: TextIO, opts: Options
) -> int:
    try:
        _require_ready(opts)
        (opts.pull_model or pull_ollama_model)(name)
        paths.set_chat_model(p, name)
    except Exception as exc:
        print(f"Error: {exc}", file=stderr)
        return 1
    print(name, file=stdout)
    return 0


def _require_ready(opts: Options, *models: str) -> None:
    if opts.require_ready is not None:
        opts.require_ready()
        return
    ollama.ready(ollama.Deps(), *models)


def pull_ollama_model(name: str) -> None:
    try:
        subprocess.run(
            ["ollama", "pull", name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
        )
    except FileNotFoundError:
        raise ModelPullError(
            "Ollama is not installed. Install it with `brew install ollama`."
        ) from None
    except subprocess.CalledProcessError:
        raise ModelPullError(f"Could not pull model {name}.") from None


def run_command(name: str, args: list[str]) -> tuple[str, str]:
    """Run a subprocess for notes.fetch_notes (see notes.RunFunc)."""
    result = subprocess.run([name, *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise notes.CommandFailed(result.stderr)
    return result.stdout, result.stderr


def run() -> None:
    """Console-script entry point."""
    sys.exit(main(sys.argv[1:]))
