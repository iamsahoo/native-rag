import os
import tempfile
import unittest

from native_rag import paths
from native_rag.paths import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    ensure_layout,
    from_home,
    load_config,
    set_chat_model,
    write_default_config,
)


class PathsTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = self._tmp.name

    def test_from_home_uses_shared_native_rag_directory(self):
        home = "/tmp/fake-home"
        got = from_home(home)
        self.assertEqual(got.docs_dir, os.path.join(home, "native-rag", "docs"))
        self.assertEqual(got.db_dir, os.path.join(home, "native-rag", "database"))
        self.assertEqual(
            got.config_path, os.path.join(home, ".native-rag", "config.toml")
        )
        self.assertEqual(
            got.notes_dir(), os.path.join(home, "native-rag", "docs", "apple-notes")
        )

    def test_ensure_layout_creates_docs_and_state_dirs(self):
        p = from_home(self.home)
        ensure_layout(p)
        self.assertTrue(os.path.isdir(p.docs_dir))
        self.assertTrue(os.path.isdir(os.path.dirname(p.config_path)))
        self.assertFalse(os.path.exists(p.db_dir))

    def test_write_default_config_creates_expected_models(self):
        p = from_home(self.home)
        ensure_layout(p)
        write_default_config(p)
        config = load_config(p)
        self.assertEqual(config.chat_model, DEFAULT_CHAT_MODEL)
        self.assertEqual(config.embed_model, DEFAULT_EMBED_MODEL)
        self.assertEqual(DEFAULT_CHAT_MODEL, "llama3.2:3b")
        self.assertEqual(DEFAULT_EMBED_MODEL, "nomic-embed-text")

    def test_write_default_config_does_not_overwrite_existing_chat_model(self):
        p = from_home(self.home)
        ensure_layout(p)
        write_default_config(p)
        set_chat_model(p, "qwen3.5:4b")
        write_default_config(p)
        self.assertEqual(load_config(p).chat_model, "qwen3.5:4b")

    def test_load_config_returns_defaults_when_file_missing(self):
        config = load_config(from_home(self.home))
        self.assertEqual(config.chat_model, "llama3.2:3b")
        self.assertEqual(config.embed_model, "nomic-embed-text")

    def test_set_chat_model_round_trips_quote_and_backslash(self):
        p = from_home(self.home)
        ensure_layout(p)
        write_default_config(p)
        tricky = 'org/"custom\\model"'
        set_chat_model(p, tricky)
        config = load_config(p)
        self.assertEqual(config.chat_model, tricky)
        self.assertEqual(config.embed_model, DEFAULT_EMBED_MODEL)

    def test_set_chat_model_round_trips_control_characters(self):
        p = from_home(self.home)
        tricky = "a\tb\nc\x7fd\u00e9\U0001f600"
        set_chat_model(p, tricky)
        self.assertEqual(load_config(p).chat_model, tricky)


if __name__ == "__main__":
    unittest.main()
