"""Start the Ollama server: prefer the Homebrew LaunchAgent, else `ollama serve`."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Callable


@dataclass
class StartConfig:
    brew_prefix: Callable[[], str]
    home: str
    launchctl: Callable[..., None]
    spawn_serve: Callable[[], None]


def default_start() -> None:
    start_with(
        StartConfig(
            brew_prefix=brew_prefix_ollama,
            home=os.path.expanduser("~"),
            launchctl=run_launchctl,
            spawn_serve=spawn_serve,
        )
    )


def start_with(cfg: StartConfig) -> None:
    try:
        prefix = cfg.brew_prefix()
    except Exception:
        prefix = None

    if prefix is not None:
        matches = sorted(glob.glob(os.path.join(prefix, "*.plist")))
        if matches:
            try:
                enable_launch_agent(matches[0], cfg.home, cfg.launchctl)
                return
            except Exception:
                pass  # fall through to `ollama serve`
    cfg.spawn_serve()


def brew_prefix_ollama() -> str:
    out = subprocess.run(
        ["brew", "--prefix", "ollama"], capture_output=True, text=True, check=True
    ).stdout
    return out.rstrip("\r\n")


def run_launchctl(*args: str) -> None:
    subprocess.run(["/bin/launchctl", *args], check=True)


def enable_launch_agent(src: str, home: str, launchctl: Callable[..., None]) -> None:
    dest_dir = os.path.join(home, "Library", "LaunchAgents")
    os.makedirs(dest_dir, mode=0o755, exist_ok=True)
    dest = os.path.join(dest_dir, os.path.basename(src))
    shutil.copyfile(src, dest)
    os.chmod(dest, 0o644)
    domain = f"gui/{os.getuid()}"
    try:
        launchctl("bootout", domain, dest)
    except Exception:
        pass  # not loaded yet; that's fine
    launchctl("bootstrap", domain, dest)


def spawn_serve() -> None:
    subprocess.Popen(
        ["ollama", "serve"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # keep running after this CLI exits
    )
