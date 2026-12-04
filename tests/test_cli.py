import io
import os
import tempfile
import unittest

from native_rag import paths
from native_rag.cli import ModelPullError, Options, main
from native_rag.notes import ExportError
from native_rag.rag import QuestionError


def ready_ok():
    return None


def not_ready():
    raise RuntimeError("Run native-rag setup.")


def noop_sync(*_):
    return 0, 0


class CliCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = self._tmp.name
        self.out = io.StringIO()
        self.err = io.StringIO()

    def run_cli(self, args, **kw):
        kw.setdefault("home", self.home)
        kw.setdefault("stdout", self.out)
        kw.setdefault("stderr", self.err)
        return main(args, Options(**kw))

    def prime_home(self):
        self.run_cli(["sync"], require_ready=ready_ok, sync_notes=noop_sync)
        self.out.truncate(0)
        self.out.seek(0)


class HelpAndUsageTest(CliCase):
    def test_help_prints_usage(self):
        self.assertEqual(self.run_cli(["-h"]), 0)
        self.assertIn("usage: native-rag", self.out.getvalue())
        self.assertIn("setup", self.out.getvalue())

    def test_long_help_flag(self):
        self.assertEqual(self.run_cli(["--help"]), 0)

    def test_no_args_is_usage_error(self):
        self.assertEqual(self.run_cli([]), 2)
        self.assertIn("usage: native-rag", self.err.getvalue())

    def test_init_is_not_a_command(self):
        self.assertEqual(self.run_cli(["init"]), 2)

    def test_q_without_query_is_an_error(self):
        self.assertEqual(self.run_cli(["q"]), 2)

    def test_extra_args_to_setup_and_sync_are_errors(self):
        self.assertEqual(self.run_cli(["setup", "x"]), 2)
        self.assertEqual(self.run_cli(["sync", "x"]), 2)


class SyncTest(CliCase):
    def test_creates_layout_and_runs_export(self):
        got = {}

        def sync_notes(notes_dir, db_dir):
            got["args"] = (notes_dir, db_dir)
            return 3, 1

        self.assertEqual(
            self.run_cli(["sync"], require_ready=ready_ok, sync_notes=sync_notes), 0
        )
        p = paths.from_home(self.home)
        self.assertTrue(os.path.isdir(p.docs_dir))
        self.assertTrue(os.path.exists(p.config_path))
        self.assertEqual(paths.load_config(p).chat_model, "llama3.2:3b")
        self.assertEqual(got["args"], (p.notes_dir(), p.db_dir))
        self.assertIn("Exported 3 notes; skipped 1; index rebuilt.", self.out.getvalue())

    def test_does_not_overwrite_chat_model(self):
        self.prime_home()
        p = paths.from_home(self.home)
        paths.set_chat_model(p, "qwen3.5:4b")
        self.run_cli(["sync"], require_ready=ready_ok, sync_notes=noop_sync)
        self.assertEqual(paths.load_config(p).chat_model, "qwen3.5:4b")

    def test_requires_setup_when_ollama_is_not_ready(self):
        synced = []
        rc = self.run_cli(
            ["sync"], require_ready=not_ready, sync_notes=lambda *_: synced.append(1)
        )
        self.assertEqual(rc, 1)
        self.assertEqual(synced, [])
        self.assertIn("Run native-rag setup.", self.err.getvalue())

    def test_reports_notes_error_to_stderr(self):
        def boom(*_):
            raise ExportError("Apple Notes sync is macOS-only.")

        rc = self.run_cli(["sync"], require_ready=ready_ok, sync_notes=boom)
        self.assertEqual(rc, 1)
        self.assertIn("Apple Notes sync is macOS-only.", self.err.getvalue())


class SetupTest(CliCase):
    def test_prints_ready_and_creates_layout(self):
        called = []

        def setup(w):
            called.append(True)
            print("Ollama is ready.", file=w)

        self.assertEqual(self.run_cli(["setup"], setup=setup), 0)
        self.assertTrue(called)
        self.assertIn("Ollama is ready.", self.out.getvalue())
        p = paths.from_home(self.home)
        self.assertTrue(os.path.isdir(p.docs_dir))
        self.assertTrue(os.path.exists(p.config_path))

    def test_reports_error_to_stderr(self):
        def setup(_w):
            raise RuntimeError("Ollama is not installed. Install it with `brew install ollama`.")

        self.assertEqual(self.run_cli(["setup"], setup=setup), 1)
        self.assertIn("brew install ollama", self.err.getvalue())


class QuestionTest(CliCase):
    def test_requires_setup_when_ollama_is_not_ready(self):
        asked = []
        rc = self.run_cli(
            ["q", "hello"], require_ready=not_ready, ask=lambda *a: asked.append(1)
        )
        self.assertEqual(rc, 1)
        self.assertEqual(asked, [])
        self.assertIn("Run native-rag setup.", self.err.getvalue())

    def test_joins_remaining_args(self):
        p = paths.from_home(self.home)
        paths.ensure_layout(p)
        paths.write_default_config(p)
        os.mkdir(p.db_dir)
        got = {}

        def ask(query, docs_dir, db_dir, embed_model, chat_model):
            got["query"] = query
            return "Fee is waived", ["/tmp/a.txt"]

        rc = self.run_cli(["q", "What", "is", "ACATS?"], require_ready=ready_ok, ask=ask)
        self.assertEqual(rc, 0)
        self.assertEqual(got["query"], "What is ACATS?")
        self.assertIn("Fee is waived", self.out.getvalue())
        self.assertIn("Sources:\n- /tmp/a.txt", self.out.getvalue())

    def test_answer_without_sources_omits_sources_section(self):
        rc = self.run_cli(
            ["q", "hi"], require_ready=ready_ok, ask=lambda *a: ("Hello", [])
        )
        self.assertEqual(rc, 0)
        self.assertEqual(self.out.getvalue(), "Hello\n")

    def test_without_index_prints_helper_error(self):
        def ask(*_):
            raise QuestionError("No index found. Run `native-rag sync`.")

        rc = self.run_cli(["q", "hello"], require_ready=ready_ok, ask=ask)
        self.assertEqual(rc, 1)
        self.assertIn("native-rag sync", self.err.getvalue())


class ModelTest(CliCase):
    def test_prints_current_chat_model(self):
        self.prime_home()
        self.assertEqual(self.run_cli(["model"]), 0)
        self.assertIn("llama3.2:3b", self.out.getvalue())

    def test_use_saves_name_after_successful_pull(self):
        self.prime_home()
        pulled = []
        rc = self.run_cli(
            ["model", "use", "qwen3.5:4b"],
            require_ready=ready_ok,
            pull_model=pulled.append,
        )
        self.assertEqual(rc, 0)
        self.assertEqual(pulled, ["qwen3.5:4b"])
        self.assertEqual(paths.load_config(paths.from_home(self.home)).chat_model, "qwen3.5:4b")

    def test_use_does_not_save_when_pull_fails(self):
        self.prime_home()

        def bad_pull(_name):
            raise ModelPullError("pull failed")

        rc = self.run_cli(
            ["model", "use", "missing:model"], require_ready=ready_ok, pull_model=bad_pull
        )
        self.assertEqual(rc, 1)
        self.assertIn("pull failed", self.err.getvalue())
        self.assertEqual(paths.load_config(paths.from_home(self.home)).chat_model, "llama3.2:3b")

    def test_use_requires_setup_when_ollama_is_not_ready(self):
        self.prime_home()
        pulled = []
        rc = self.run_cli(
            ["model", "use", "qwen3.5:4b"], require_ready=not_ready, pull_model=pulled.append
        )
        self.assertEqual(rc, 1)
        self.assertEqual(pulled, [])
        self.assertIn("Run native-rag setup.", self.err.getvalue())

    def test_bad_model_subcommand_is_usage_error(self):
        self.assertEqual(self.run_cli(["model", "drop", "x"]), 2)
        self.assertEqual(self.run_cli(["model", "use"]), 2)


if __name__ == "__main__":
    unittest.main()
