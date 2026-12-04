import os
import tempfile
import unittest

from native_rag import rag
from native_rag.models import Document
from native_rag.rag import (
    RETRIEVAL_K,
    AskDeps,
    BatchedEmbeddings,
    QuestionError,
    answer_question,
    load_documents,
    open_store,
    rebuild,
    split_text,
)


class RecordingEmbedder:
    def __init__(self, fail_times=0):
        self.calls = []
        self.fail_times = fail_times

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError("tokenize EOF")
        return [[float(len(t))] for t in texts]

    def embed_query(self, text):
        return [float(len(text))]


class HashEmbedder:
    @staticmethod
    def _vec(text):
        v = [0.0] * 8
        for i, ch in enumerate(text):
            v[i % 8] += float(ord(ch) % 17 + 1)
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = self._tmp.name


class BatchedEmbeddingsTest(unittest.TestCase):
    def test_splits_into_batches(self):
        inner = RecordingEmbedder()
        vectors = BatchedEmbeddings(inner, 2).embed_documents(["a", "bb", "ccc", "dddd", "e"])
        self.assertEqual(inner.calls, [["a", "bb"], ["ccc", "dddd"], ["e"]])
        self.assertEqual(len(vectors), 5)
        self.assertEqual(vectors[0][0], 1)
        self.assertEqual(vectors[3][0], 4)

    def test_retries_a_failed_batch(self):
        inner = RecordingEmbedder(fail_times=1)
        vectors = BatchedEmbeddings(inner, 2).embed_documents(["a", "b"])
        self.assertEqual(inner.calls, [["a", "b"], ["a", "b"]])
        self.assertEqual(len(vectors), 2)

    def test_gives_up_after_max_retries(self):
        inner = RecordingEmbedder(fail_times=99)
        with self.assertRaises(RuntimeError):
            BatchedEmbeddings(inner, 2).embed_documents(["a", "b"])
        self.assertEqual(len(inner.calls), rag.EMBED_BATCH_RETRIES)


class AnswerQuestionTest(TmpCase):
    def make_db(self):
        db_dir = os.path.join(self.dir, "db")
        os.mkdir(db_dir)
        return db_dir

    def test_requires_existing_index(self):
        with self.assertRaises(QuestionError) as cm:
            answer_question(
                "What is ACATS?",
                os.path.join(self.dir, "docs"),
                os.path.join(self.dir, "db"),
                "nomic-embed-text",
                "llama3.2:3b",
                AskDeps(),
            )
        self.assertEqual(str(cm.exception), "No index found. Run `native-rag sync`.")

    def test_returns_answer_and_unique_sources(self):
        db_dir = self.make_db()
        docs_dir = os.path.join(self.dir, "docs")
        seen = {}

        class Store:
            def similarity_search(self, query, k):
                seen["query"], seen["k"] = query, k
                return [
                    Document(source="/tmp/a.txt", content="waived"),
                    Document(source="/tmp/a.txt", content="also waived"),
                    Document(source="/tmp/b.txt", content="other"),
                ]

        def open_(docs, db, embed):
            seen["open"] = (docs, db, embed)
            return Store()

        def chat(model, system, user):
            seen["chat"] = (model, system, user)
            return "Fee is waived"

        answer, sources = answer_question(
            "What is ACATS?", docs_dir, db_dir, "nomic-embed-text", "llama3.2:3b",
            AskDeps(open_store=open_, chat=chat),
        )
        self.assertEqual(answer, "Fee is waived")
        self.assertEqual(sources, ["/tmp/a.txt", "/tmp/b.txt"])
        self.assertEqual(seen["open"], (docs_dir, db_dir, "nomic-embed-text"))
        self.assertEqual((seen["query"], seen["k"]), ("What is ACATS?", RETRIEVAL_K))
        model, system, user = seen["chat"]
        self.assertEqual(model, "llama3.2:3b")
        self.assertIn("waived", system)
        self.assertIn("/tmp/a.txt", system)
        self.assertEqual(user, "What is ACATS?")

    def test_maps_connection_refused_to_setup_error(self):
        db_dir = self.make_db()

        def open_(*_):
            raise RuntimeError("connection refused")

        with self.assertRaises(QuestionError) as cm:
            answer_question("q", "d", db_dir, "e", "c", AskDeps(open_store=open_))
        self.assertEqual(str(cm.exception), "Run native-rag setup.")

    def test_maps_model_not_found_to_missing_chat_model(self):
        db_dir = self.make_db()

        class Store:
            def similarity_search(self, query, k):
                return []

        def chat(*_):
            raise RuntimeError("model 'llama3.2:3b' not found")

        with self.assertRaises(QuestionError) as cm:
            answer_question(
                "q", "d", db_dir, "e", "c",
                AskDeps(open_store=lambda *_: Store(), chat=chat),
            )
        self.assertEqual(
            str(cm.exception), "Chat model is missing. Run `native-rag model use <name>`."
        )

    def test_does_not_remap_unrelated_model_errors(self):
        db_dir = self.make_db()

        def open_(*_):
            raise RuntimeError("embedding model failed")

        with self.assertRaises(RuntimeError) as cm:
            answer_question("q", "d", db_dir, "e", "c", AskDeps(open_store=open_))
        self.assertNotIsInstance(cm.exception, QuestionError)
        self.assertEqual(str(cm.exception), "embedding model failed")


class LoadDocumentsTest(TmpCase):
    def test_reads_text_and_skips_unknown_types(self):
        def w(path, data):
            with open(path, "wb") as fh:
                fh.write(data)

        w(os.path.join(self.dir, "note.md"), b"hello md")
        w(os.path.join(self.dir, "note.txt"), b"hello txt")
        w(os.path.join(self.dir, "skip.bin"), b"nope")
        nested = os.path.join(self.dir, "sub")
        os.mkdir(nested)
        w(os.path.join(nested, "nested.txt"), b"nested")

        by_source = {d.source: d.content for d in load_documents(self.dir)}
        self.assertEqual(by_source[os.path.join(self.dir, "note.md")], "hello md")
        self.assertEqual(by_source[os.path.join(self.dir, "note.txt")], "hello txt")
        self.assertEqual(by_source[os.path.join(nested, "nested.txt")], "nested")
        self.assertNotIn(os.path.join(self.dir, "skip.bin"), by_source)

    def test_missing_directory_yields_no_documents(self):
        self.assertEqual(load_documents(os.path.join(self.dir, "nope")), [])

    def test_drops_invalid_utf8_bytes(self):
        with open(os.path.join(self.dir, "bad.txt"), "wb") as fh:
            fh.write(b"ok\xff\xfeok")
        (doc,) = load_documents(self.dir)
        self.assertEqual(doc.content, "okok")

    def test_extracts_pdf_text(self):
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        with open(os.path.join(self.dir, "blank.pdf"), "wb") as fh:
            writer.write(fh)
        (doc,) = load_documents(self.dir)
        self.assertTrue(doc.source.endswith("blank.pdf"))
        self.assertEqual(doc.content.strip(), "")


class SplitTextTest(unittest.TestCase):
    def test_empty_and_short_text(self):
        self.assertEqual(split_text("", 10, 2), [])
        self.assertEqual(split_text("short", 10, 2), ["short"])

    def test_overlapping_chunks_cover_text(self):
        text = "abcdefghijklmnopqrstuvwxyz"
        chunks = split_text(text, 10, 3)
        self.assertEqual(chunks[0], "abcdefghij")
        self.assertEqual(chunks[1], "hijklmnopq")
        self.assertEqual(chunks[-1][-1], "z")
        self.assertEqual(chunks[0][-3:], chunks[1][:3])

    def test_overlap_not_smaller_than_chunk_still_terminates(self):
        chunks = split_text("x" * 50, 10, 10)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[-1][-1], "x")

    def test_counts_characters_not_bytes(self):
        text = "é" * 25
        self.assertEqual([len(c) for c in split_text(text, 10, 0)], [10, 10, 5])


class RebuildTest(TmpCase):
    def test_creates_index_and_retrieves_source(self):
        docs_dir = os.path.join(self.dir, "docs")
        os.mkdir(docs_dir)
        source = os.path.join(docs_dir, "fee.txt")
        with open(source, "w") as fh:
            fh.write("The ACATS fee is waived.")
        db_dir = os.path.join(self.dir, "database")
        embed = HashEmbedder()

        rebuild(docs_dir, db_dir, "dummy", embed)

        store = open_store(db_dir, embed)
        docs = store.similarity_search("ACATS fee", 1)
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].source, source)
        self.assertIn("waived", docs[0].content)

    def test_ranks_the_closest_chunk_first(self):
        docs_dir = os.path.join(self.dir, "docs")
        os.mkdir(docs_dir)
        for name, text in (("a.txt", "aaaa"), ("b.txt", "zzzz zzzz")):
            with open(os.path.join(docs_dir, name), "w") as fh:
                fh.write(text)
        db_dir = os.path.join(self.dir, "database")

        class AxisEmbedder:
            def embed_documents(self, texts):
                return [self._v(t) for t in texts]

            def embed_query(self, text):
                return self._v(text)

            @staticmethod
            def _v(text):
                return [1.0, 0.0] if text.startswith("a") else [0.0, 1.0]

        rebuild(docs_dir, db_dir, "dummy", AxisEmbedder())
        store = open_store(db_dir, AxisEmbedder())
        top = store.similarity_search("zebra", 2)
        self.assertEqual([os.path.basename(d.source) for d in top], ["b.txt", "a.txt"])

    def test_empty_docs_dir_still_creates_a_usable_database(self):
        docs_dir = os.path.join(self.dir, "docs")
        os.mkdir(docs_dir)
        db_dir = os.path.join(self.dir, "database")
        rebuild(docs_dir, db_dir, "dummy", HashEmbedder())
        self.assertTrue(os.path.isdir(db_dir))
        self.assertEqual(open_store(db_dir, HashEmbedder()).similarity_search("x", 5), [])

    def test_rebuild_replaces_stale_vectors_when_docs_disappear(self):
        docs_dir = os.path.join(self.dir, "docs")
        os.mkdir(docs_dir)
        with open(os.path.join(docs_dir, "a.txt"), "w") as fh:
            fh.write("hello")
        db_dir = os.path.join(self.dir, "database")
        rebuild(docs_dir, db_dir, "dummy", HashEmbedder())
        os.remove(os.path.join(docs_dir, "a.txt"))
        rebuild(docs_dir, db_dir, "dummy", HashEmbedder())
        self.assertEqual(open_store(db_dir, HashEmbedder()).similarity_search("hello", 5), [])


if __name__ == "__main__":
    unittest.main()
