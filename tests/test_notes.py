import glob
import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

from native_rag import notes
from native_rag.notes import (
    AppleNote,
    CommandFailed,
    ExportError,
    fetch_notes,
    note_filename,
    parse_export_payload,
    sync,
    write_export,
)

INVALID = "Notes returned invalid export data."


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def leftover(self, pattern):
        return glob.glob(os.path.join(self.root, pattern))


class FetchNotesTest(unittest.TestCase):
    def test_runs_jxa_and_returns_export(self):
        payload = json.dumps(
            {"notes": [{"id": "note/1", "title": "Ideas", "body": "Build it"}], "skipped": 3}
        )
        got = {}

        def run(name, args):
            got["args"] = [name, *args]
            return payload, ""

        result, skipped = fetch_notes("darwin", run)
        self.assertEqual(result, [AppleNote("note/1", "Ideas", "Build it")])
        self.assertEqual(skipped, 3)
        args = got["args"]
        self.assertEqual(len(args), 5)
        self.assertEqual(args[:4], ["osascript", "-l", "JavaScript", "-e"])
        script = args[4]
        self.assertIn("Notes.notes()", script)
        self.assertNotIn("passwordProtected", script)
        for want in (
            "String(note.id())",
            'String(note.name() || "")',
            'String(note.plaintext() || "")',
            "catch (error)",
            "skipped += 1",
            "JSON.stringify({notes: exported, skipped})",
        ):
            self.assertIn(want, script)

    def test_rejects_non_macos_without_subprocess(self):
        def run(name, args):
            self.fail("run should not be called")

        with self.assertRaises(ExportError) as cm:
            fetch_notes("linux", run)
        self.assertIn("macOS-only", str(cm.exception))

    def test_reports_missing_osascript(self):
        def run(name, args):
            raise FileNotFoundError(name)

        with self.assertRaises(ExportError) as cm:
            fetch_notes("darwin", run)
        self.assertIn("osascript is unavailable", str(cm.exception))

    def test_reports_automation_permission_failure(self):
        for stderr in (
            "execution error: Not authorized to send Apple events. (-1743)",
            "Notes is not authorized for automation",
            "Operation not permitted: private note content",
        ):
            with self.subTest(stderr=stderr):
                def run(name, args, stderr=stderr):
                    raise CommandFailed(stderr)

                with self.assertRaises(ExportError) as cm:
                    fetch_notes("darwin", run)
                msg = str(cm.exception)
                self.assertIn("System Settings > Privacy & Security > Automation", msg)
                self.assertNotIn(stderr, msg)

    def test_reports_safe_generic_automation_failure(self):
        stderr = "Notes failed while reading private note content"

        def run(name, args):
            raise CommandFailed(stderr)

        with self.assertRaises(ExportError) as cm:
            fetch_notes("darwin", run)
        msg = str(cm.exception)
        self.assertEqual(msg, "Apple Notes automation failed.")
        self.assertNotIn(stderr, msg)
        self.assertNotIn("System Settings", msg)

    def test_rejects_invalid_stdout(self):
        with self.assertRaises(ExportError) as cm:
            fetch_notes("darwin", lambda n, a: ("not json", ""))
        self.assertEqual(str(cm.exception), INVALID)


class ParseExportPayloadTest(unittest.TestCase):
    def test_returns_notes_and_skipped_count(self):
        payload = json.dumps(
            {
                "notes": [
                    {"id": "note/1", "title": "Ideas", "body": "Build it"},
                    {"id": "note/2", "title": "", "body": ""},
                ],
                "skipped": 2,
            }
        )
        result, skipped = parse_export_payload(payload)
        self.assertEqual(
            result, [AppleNote("note/1", "Ideas", "Build it"), AppleNote("note/2")]
        )
        self.assertEqual(skipped, 2)

    def test_rejects_invalid_output(self):
        for payload in (
            "{not json",
            "[]",
            "{}",
            '{"notes": "invalid", "skipped": 0}',
            '{"notes": [], "skipped": "0"}',
            '{"notes": [], "skipped": true}',
            '{"notes": [{}], "skipped": 0}',
            '{"notes": [{"id": 1, "title": "Title", "body": "Body"}], "skipped": 0}',
            '{"notes": [{"id": "1", "title": null, "body": "Body"}], "skipped": 0}',
            '{"notes": [{"id": "1", "title": "Title", "body": false}], "skipped": 0}',
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ExportError) as cm:
                    parse_export_payload(payload)
                self.assertEqual(str(cm.exception), INVALID)

    def test_rejects_extra_note_fields(self):
        payload = (
            '{"notes":[{"id":"1","title":"Title","body":"Body","account":"Private"}],'
            '"skipped":0}'
        )
        with self.assertRaises(ExportError) as cm:
            parse_export_payload(payload)
        self.assertEqual(str(cm.exception), INVALID)

    def test_rejects_negative_skipped_count(self):
        with self.assertRaises(ExportError):
            parse_export_payload('{"notes":[],"skipped":-1}')

    def test_rejects_empty_and_duplicate_note_ids(self):
        for payload in (
            '{"notes":[{"id":"","title":"Title","body":"Body"}],"skipped":0}',
            '{"notes":[{"id":"duplicate","title":"First","body":"Body"},'
            '{"id":"duplicate","title":"Second","body":"Body"}],"skipped":0}',
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(ExportError):
                    parse_export_payload(payload)


class NoteFilenameTest(unittest.TestCase):
    def test_is_stable_and_hides_note_id(self):
        note_id = "x-coredata://private-id"
        filename = note_filename(note_id)
        want = hashlib.sha256(note_id.encode()).hexdigest()[:20] + ".txt"
        self.assertEqual(filename, want)
        self.assertEqual(filename, note_filename(note_id))
        self.assertNotIn("private-id", filename)


class WriteExportTest(TmpCase):
    def test_replaces_stale_files_and_preserves_sibling_docs(self):
        export_dir = os.path.join(self.root, "docs", "apple-notes")
        os.makedirs(export_dir)
        write(os.path.join(export_dir, "stale.txt"), "stale")
        sibling = os.path.join(self.root, "docs", "keep.txt")
        write(sibling, "keep")

        write_export([AppleNote("1", "  Ideas  ", "  Build it  ")], export_dir)

        entries = glob.glob(os.path.join(export_dir, "*.txt"))
        self.assertEqual(len(entries), 1)
        self.assertFalse(os.path.exists(os.path.join(export_dir, "stale.txt")))
        self.assertEqual(read(sibling), "keep")
        self.assertEqual(read(entries[0]), "Title: Ideas\n\nBuild it\n")

    def test_preserves_old_export_when_staging_write_fails(self):
        export_dir = os.path.join(self.root, "docs", "apple-notes")
        os.makedirs(export_dir)
        old = os.path.join(export_dir, "old.txt")
        write(old, "old")

        def boom(*args):
            raise OSError("disk full")

        with mock.patch.object(notes, "_write_file", boom):
            with self.assertRaises(OSError) as cm:
                write_export([AppleNote("1", "Title", "Body")], export_dir)
        self.assertIn("disk full", str(cm.exception))
        self.assertEqual(read(old), "old")
        self.assertEqual(
            glob.glob(os.path.join(os.path.dirname(export_dir), ".apple-notes-*")), []
        )

    def test_restores_old_export_when_final_replace_fails(self):
        export_dir = os.path.join(self.root, "docs", "apple-notes")
        os.makedirs(export_dir)
        old = os.path.join(export_dir, "old.txt")
        write(old, "old")

        real = os.rename
        failed = []

        def flaky(source, target):
            if target == export_dir and not failed:
                failed.append(True)
                raise OSError("rename failed")
            return real(source, target)

        with mock.patch.object(notes, "_rename_path", flaky):
            with self.assertRaises(OSError) as cm:
                write_export([AppleNote("1", "Title", "New body")], export_dir)
        self.assertIn("rename failed", str(cm.exception))
        self.assertEqual(read(old), "old")
        self.assertEqual(
            glob.glob(os.path.join(os.path.dirname(export_dir), ".apple-notes-*")), []
        )


class SyncTest(TmpCase):
    def make_db(self):
        db_dir = os.path.join(self.root, "db")
        os.mkdir(db_dir)
        old_index = os.path.join(db_dir, "old-index")
        write(old_index, "old")
        return db_dir, old_index

    @staticmethod
    def build_new_index(staging):
        os.mkdir(staging)
        write(os.path.join(staging, "new-index"), "new")

    def test_builds_staging_then_swaps_existing_db(self):
        export_dir = os.path.join(self.root, "docs", "apple-notes")
        db_dir, old_index = self.make_db()
        events = []

        def fetch():
            events.append("fetch")
            return [AppleNote("1", "Private title", "Private body")], 2

        def rebuild(docs_dir, staging):
            events.append("rebuild")
            self.assertEqual(docs_dir, os.path.dirname(export_dir))
            self.assertEqual(os.path.dirname(staging), self.root)
            self.assertTrue(os.path.basename(staging).startswith(".db-staging-"))
            self.assertFalse(os.path.exists(staging))
            self.assertTrue(os.path.exists(old_index), "old index must survive rebuild")
            self.build_new_index(staging)

        exported, skipped = sync(export_dir, db_dir, fetch, rebuild)
        self.assertEqual((exported, skipped), (1, 2))
        self.assertEqual(events, ["fetch", "rebuild"])
        self.assertFalse(os.path.exists(old_index))
        self.assertEqual(read(os.path.join(db_dir, "new-index")), "new")
        self.assertEqual(self.leftover(".db-*"), [])

    def test_preserves_existing_db_when_rebuild_fails(self):
        db_dir, old_index = self.make_db()

        def rebuild(_docs, staging):
            self.assertFalse(os.path.exists(staging))
            os.mkdir(staging)
            write(os.path.join(staging, "partial"), "partial")
            raise RuntimeError("sensitive rebuild details")

        with self.assertRaises(ExportError) as cm:
            sync(os.path.join(self.root, "docs", "apple-notes"), db_dir, lambda: ([], 0), rebuild)
        self.assertEqual(str(cm.exception), "Notes were exported, but the index rebuild failed.")
        self.assertEqual(read(old_index), "old")
        self.assertEqual(self.leftover(".db-*"), [])

    def test_restores_existing_db_when_final_swap_fails(self):
        db_dir, old_index = self.make_db()
        real = os.rename

        def flaky(source, target):
            if os.path.basename(source).startswith(".db-staging-") and target == db_dir:
                raise OSError("sensitive rename details")
            return real(source, target)

        with mock.patch.object(notes, "_rename_path", flaky):
            with self.assertRaises(ExportError) as cm:
                sync(
                    os.path.join(self.root, "docs", "apple-notes"),
                    db_dir,
                    lambda: ([], 0),
                    lambda _d, staging: self.build_new_index(staging),
                )
        self.assertEqual(str(cm.exception), "Notes were exported, but the index rebuild failed.")
        self.assertEqual(read(old_index), "old")
        self.assertEqual(self.leftover(".db-*"), [])

    def test_promotes_staging_when_no_old_db_exists(self):
        db_dir = os.path.join(self.root, "db")

        def rebuild(_docs, staging):
            self.assertFalse(os.path.exists(db_dir))
            self.assertFalse(os.path.exists(staging))
            self.build_new_index(staging)

        exported, skipped = sync(
            os.path.join(self.root, "docs", "apple-notes"), db_dir, lambda: ([], 3), rebuild
        )
        self.assertEqual((exported, skipped), (0, 3))
        self.assertTrue(os.path.exists(os.path.join(db_dir, "new-index")))
        self.assertEqual(self.leftover(".db-*"), [])

    def test_preserves_db_when_fetch_fails(self):
        db_dir, _ = self.make_db()
        marker = os.path.join(db_dir, "keep")
        write(marker, "old")
        called = []

        def fetch():
            raise ExportError("safe failure")

        with self.assertRaises(ExportError) as cm:
            sync(
                os.path.join(self.root, "docs", "apple-notes"),
                db_dir,
                fetch,
                lambda *_: called.append(True),
            )
        self.assertEqual(str(cm.exception), "safe failure")
        self.assertTrue(os.path.exists(marker))
        self.assertEqual(called, [])

    def test_preserves_db_when_export_staging_fails(self):
        db_dir, _ = self.make_db()
        marker = os.path.join(db_dir, "keep")
        write(marker, "old")
        called = []

        def boom(*_):
            raise OSError("disk full")

        with mock.patch.object(notes, "_write_export", boom):
            with self.assertRaises(ExportError) as cm:
                sync(
                    os.path.join(self.root, "docs", "apple-notes"),
                    db_dir,
                    lambda: ([], 0),
                    lambda *_: called.append(True),
                )
        self.assertEqual(str(cm.exception), "Apple Notes export failed.")
        self.assertTrue(os.path.exists(marker))
        self.assertEqual(called, [])

    def test_wraps_rebuild_failure_without_sensitive_text(self):
        export_dir = os.path.join(self.root, "docs", "apple-notes")
        sensitive = "private embedding credentials"

        def rebuild(*_):
            raise RuntimeError(sensitive)

        with self.assertRaises(ExportError) as cm:
            sync(
                export_dir,
                os.path.join(self.root, "db"),
                lambda: ([AppleNote("1", "Secret title", "Secret body")], 0),
                rebuild,
            )
        self.assertEqual(str(cm.exception), "Notes were exported, but the index rebuild failed.")
        self.assertNotIn(sensitive, str(cm.exception))
        self.assertTrue(os.path.exists(export_dir))
        self.assertFalse(os.path.exists(os.path.join(self.root, "db")))
        self.assertEqual(self.leftover(".db-*"), [])


if __name__ == "__main__":
    unittest.main()
