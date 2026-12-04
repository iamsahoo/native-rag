import io
import unittest

from native_rag.ollama import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DID_NOT_START_MSG,
    NOT_INSTALLED_MSG,
    READY_MSG,
    SETUP_HINT,
    Deps,
    OllamaError,
    ready,
    setup,
)

OLLAMA_BIN = "/opt/homebrew/bin/ollama"


def found(_name):
    return OLLAMA_BIN


def missing(_name):
    raise FileNotFoundError("not found")


class ReadyTest(unittest.TestCase):
    def test_fails_when_ollama_is_missing(self):
        with self.assertRaises(OllamaError) as cm:
            ready(Deps(look_path=missing))
        self.assertEqual(str(cm.exception), SETUP_HINT)

    def test_fails_when_server_is_down(self):
        def down():
            raise RuntimeError("connection refused")

        with self.assertRaises(OllamaError) as cm:
            ready(Deps(look_path=found, list=down))
        self.assertEqual(str(cm.exception), SETUP_HINT)

    def test_succeeds_when_server_responds(self):
        ready(Deps(look_path=found, list=lambda: "NAME\nllama3.2:3b\n"))

    def test_fails_when_required_model_is_missing(self):
        with self.assertRaises(OllamaError) as cm:
            ready(
                Deps(look_path=found, list=lambda: "NAME\nllama3.2:3b\n"),
                "nomic-embed-text",
            )
        self.assertEqual(str(cm.exception), SETUP_HINT)

    def test_model_name_without_tag_matches_any_tag(self):
        ready(
            Deps(look_path=found, list=lambda: "NAME\nnomic-embed-text:latest  abc\n"),
            "nomic-embed-text",
        )


class SetupTest(unittest.TestCase):
    def test_fails_when_ollama_is_missing(self):
        with self.assertRaises(OllamaError) as cm:
            setup(io.StringIO(), Deps(look_path=missing))
        self.assertEqual(str(cm.exception), NOT_INSTALLED_MSG)

    def test_starts_server_then_pulls_default_models(self):
        state = {"started": False, "list_calls": 0}
        pulled = []

        def list_():
            state["list_calls"] += 1
            if not state["started"]:
                raise RuntimeError("not running")
            return "NAME\n"

        def start():
            state["started"] = True

        out = io.StringIO()
        setup(
            out,
            Deps(
                look_path=found,
                list=list_,
                start=start,
                pull=lambda name, w: pulled.append(name),
                sleep=lambda _s: None,
            ),
        )
        self.assertTrue(state["started"])
        self.assertGreaterEqual(state["list_calls"], 2)
        self.assertEqual(pulled, [DEFAULT_EMBED_MODEL, DEFAULT_CHAT_MODEL])
        self.assertIn(READY_MSG, out.getvalue())

    def test_skips_start_when_already_running(self):
        started = []
        setup(
            io.StringIO(),
            Deps(
                look_path=found,
                list=lambda: "NAME\nllama3.2:3b\n",
                start=lambda: started.append(True),
                pull=lambda n, w: None,
            ),
        )
        self.assertEqual(started, [])

    def test_waits_for_server_after_start(self):
        sleeps = []
        calls = {"n": 0}

        def list_():
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("not running")
            return "NAME\n"

        setup(
            io.StringIO(),
            Deps(
                look_path=found,
                list=list_,
                start=lambda: None,
                pull=lambda n, w: None,
                sleep=lambda s: sleeps.append(s),
            ),
        )
        self.assertEqual(len(sleeps), 1)

    def test_fails_when_server_does_not_come_up(self):
        def down():
            raise RuntimeError("not running")

        with self.assertRaises(OllamaError) as cm:
            setup(
                io.StringIO(),
                Deps(look_path=found, list=down, start=lambda: None, sleep=lambda s: None),
            )
        self.assertEqual(str(cm.exception), DID_NOT_START_MSG)

    def test_reports_pull_failure(self):
        def bad_pull(name, w):
            raise RuntimeError("network")

        with self.assertRaises(OllamaError) as cm:
            setup(
                io.StringIO(),
                Deps(look_path=found, list=lambda: "NAME\n", pull=bad_pull),
            )
        self.assertEqual(str(cm.exception), "Could not pull model nomic-embed-text.")


if __name__ == "__main__":
    unittest.main()
