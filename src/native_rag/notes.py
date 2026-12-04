"""Apple Notes export (via JXA/osascript) and atomic index refresh."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Callable

EXPORT_JXA = """
const Notes = Application("Notes");
const exported = [];
let skipped = 0;

for (const note of Notes.notes()) {
    try {
        exported.push({
            id: String(note.id()),
            title: String(note.name() || ""),
            body: String(note.plaintext() || "")
        });
    } catch (error) {
        skipped += 1;
    }
}

JSON.stringify({notes: exported, skipped});
"""


@dataclass(frozen=True)
class AppleNote:
    id: str
    title: str = ""
    body: str = ""


class ExportError(Exception):
    """User-facing export problem; the message never contains note content."""


class CommandFailed(Exception):
    """A subprocess exited non-zero. `stderr` is kept for classification only."""

    def __init__(self, stderr: str = ""):
        super().__init__("command failed")
        self.stderr = stderr


# run(name, args) -> (stdout, stderr). Raises FileNotFoundError if the binary is
# missing and CommandFailed on a non-zero exit.
RunFunc = Callable[[str, list[str]], tuple[str, str]]
FetchFunc = Callable[[], tuple[list[AppleNote], int]]
RebuildFunc = Callable[[str, str], None]


def _write_file(path: str, data: bytes, mode: int) -> None:
    with open(path, "wb") as fh:
        fh.write(data)
    os.chmod(path, mode)


_rename_path = os.rename  # indirection points so tests can inject failures


def note_filename(note_id: str) -> str:
    return hashlib.sha256(note_id.encode("utf-8")).hexdigest()[:20] + ".txt"


def parse_export_payload(payload: str) -> tuple[list[AppleNote], int]:
    invalid = ExportError("Notes returned invalid export data.")

    try:
        root = json.loads(payload)
    except ValueError:
        raise invalid from None
    if not isinstance(root, dict) or "notes" not in root or "skipped" not in root:
        raise invalid

    skipped = root["skipped"]
    if isinstance(skipped, bool) or not isinstance(skipped, int) or skipped < 0:
        raise invalid

    items = root["notes"]
    if not isinstance(items, list):
        raise invalid

    notes: list[AppleNote] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict) or len(item) != 3:
            raise invalid
        note_id, title, body = item.get("id"), item.get("title"), item.get("body")
        if not all(isinstance(v, str) for v in (note_id, title, body)):
            raise invalid
        if note_id == "" or note_id in seen:
            raise invalid
        seen.add(note_id)
        notes.append(AppleNote(id=note_id, title=title, body=body))
    return notes, skipped


def fetch_notes(platform: str, run: RunFunc) -> tuple[list[AppleNote], int]:
    if platform != "darwin":
        raise ExportError("Apple Notes sync is macOS-only.")

    try:
        stdout, _ = run("osascript", ["-l", "JavaScript", "-e", EXPORT_JXA.strip()])
    except FileNotFoundError:
        raise ExportError(
            "Apple Notes sync failed because osascript is unavailable."
        ) from None
    except CommandFailed as exc:
        lower = exc.stderr.lower()
        for signal in ("-1743", "not authorized", "not permitted"):
            if signal in lower:
                raise ExportError(
                    "Apple Notes sync needs macOS Automation permission. Allow access "
                    "under System Settings > Privacy & Security > Automation."
                ) from None
        raise ExportError("Apple Notes automation failed.") from None
    except Exception:
        raise ExportError("Apple Notes automation failed.") from None
    return parse_export_payload(stdout)


def write_export(notes: list[AppleNote], export_dir: str) -> None:
    parent = os.path.dirname(export_dir)
    os.makedirs(parent, mode=0o755, exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".apple-notes-", dir=parent)

    backup = ""
    cleanup_staging = True
    try:
        for note in notes:
            content = f"Title: {note.title.strip()}\n\n{note.body.strip()}\n"
            _write_file(
                os.path.join(staging, note_filename(note.id)),
                content.encode("utf-8"),
                0o644,
            )

        if os.path.lexists(export_dir):
            backup = _unused_hidden_path(parent, ".apple-notes-backup-")
            _rename_path(export_dir, backup)

        try:
            _rename_path(staging, export_dir)
        except Exception:
            if backup:
                try:
                    _rename_path(backup, export_dir)
                except Exception:
                    pass
            raise
        cleanup_staging = False
        if backup:
            shutil.rmtree(backup, ignore_errors=True)
    finally:
        if cleanup_staging:
            shutil.rmtree(staging, ignore_errors=True)


_write_export = write_export


def sync(
    export_dir: str, db_dir: str, fetch: FetchFunc, rebuild: RebuildFunc
) -> tuple[int, int]:
    notes, skipped = fetch()

    try:
        _write_export(notes, export_dir)
    except ExportError:
        raise
    except Exception:
        raise ExportError("Apple Notes export failed.") from None

    try:
        _refresh_index(os.path.dirname(export_dir), db_dir, rebuild)
    except Exception:
        raise ExportError("Notes were exported, but the index rebuild failed.") from None
    return len(notes), skipped


def _refresh_index(docs_dir: str, db_dir: str, rebuild: RebuildFunc) -> None:
    parent = os.path.dirname(db_dir)
    base = os.path.basename(db_dir)
    staging = _unused_hidden_path(parent, f".{base}-staging-")

    backup = ""
    try:
        rebuild(docs_dir, staging)
        if not os.path.lexists(staging):
            raise RuntimeError("Index rebuild did not create a database.")

        if os.path.lexists(db_dir):
            backup = _unused_hidden_path(parent, f".{base}-backup-")
            _rename_path(db_dir, backup)

        try:
            _rename_path(staging, db_dir)
        except Exception:
            if backup:
                try:
                    _rename_path(backup, db_dir)
                except Exception:
                    pass
            raise
        if backup:
            _remove_path(backup)
            backup = ""
        staging = ""
    finally:
        if staging:
            shutil.rmtree(staging, ignore_errors=True)
        if backup and os.path.lexists(backup) and not os.path.lexists(db_dir):
            try:
                _rename_path(backup, db_dir)
            except Exception:
                pass
        if backup:
            _remove_path(backup)


def _unused_hidden_path(parent: str, prefix: str) -> str:
    os.makedirs(parent, mode=0o755, exist_ok=True)
    path = tempfile.mkdtemp(prefix=prefix, dir=parent)
    os.rmdir(path)
    return path


def _remove_path(path: str) -> None:
    if not os.path.lexists(path):
        return
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, ignore_errors=True)
        return
    try:
        os.remove(path)
    except OSError:
        pass
