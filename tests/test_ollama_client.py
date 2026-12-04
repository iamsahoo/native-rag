import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from native_rag import ollama_client
from native_rag.ollama_client import OllamaEmbedder, default_chat, ollama_base_url


class _Handler(BaseHTTPRequestHandler):
    requests: list = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, body))
        status, payload = 200, {}
        if self.path == "/api/embed":
            if body["model"] == "broken":
                status, payload = 500, {"error": "model failed to load"}
            elif body["model"] == "empty":
                payload = {"embeddings": []}
            else:
                payload = {"embeddings": [[1.0, 2.0] for _ in body["input"]]}
        elif self.path == "/api/chat":
            payload = {"message": {"content": "hello there"}}
        else:
            status, payload = 502, None
        data = b"upstream exploded" if payload is None else json.dumps(payload).encode()
        self.send_response(status)
        self.end_headers()
        self.wfile.write(data)


class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _Handler)
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Handler.requests = []

    def test_embed_documents_posts_model_and_inputs(self):
        vectors = OllamaEmbedder("m", self.base).embed_documents(["a", "b"])
        self.assertEqual(vectors, [[1.0, 2.0], [1.0, 2.0]])
        self.assertEqual(_Handler.requests, [("/api/embed", {"model": "m", "input": ["a", "b"]})])

    def test_embed_documents_empty_makes_no_request(self):
        self.assertEqual(OllamaEmbedder("m", self.base).embed_documents([]), [])
        self.assertEqual(_Handler.requests, [])

    def test_embed_query_returns_single_vector(self):
        self.assertEqual(OllamaEmbedder("m", self.base).embed_query("q"), [1.0, 2.0])

    def test_server_error_message_is_surfaced(self):
        with self.assertRaises(RuntimeError) as cm:
            OllamaEmbedder("broken", self.base).embed_documents(["a"])
        self.assertEqual(str(cm.exception), "model failed to load")

    def test_empty_embeddings_is_an_error(self):
        with self.assertRaises(RuntimeError) as cm:
            OllamaEmbedder("empty", self.base).embed_documents(["a"])
        self.assertIn("no embeddings", str(cm.exception))

    def test_connection_refused_text_survives_for_error_mapping(self):
        with self.assertRaises(Exception) as cm:
            OllamaEmbedder("m", "http://127.0.0.1:1").embed_documents(["a"])
        text = str(cm.exception).lower()
        self.assertTrue("connect" in text or "refused" in text)

    def test_default_chat_sends_expected_payload(self):
        with mock.patch.object(ollama_client, "ollama_base_url", return_value=self.base):
            self.assertEqual(default_chat("llama", "SYS", "USER"), "hello there")
        (path, body), = _Handler.requests
        self.assertEqual(path, "/api/chat")
        self.assertEqual(body["model"], "llama")
        self.assertEqual(
            body["messages"],
            [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}],
        )
        self.assertIs(body["stream"], False)
        self.assertIs(body["think"], False)
        self.assertEqual(body["options"], {"temperature": 0, "num_predict": 300})


class BaseUrlTest(unittest.TestCase):
    def test_defaults_and_normalization(self):
        cases = {
            None: "http://localhost:11434",
            "": "http://localhost:11434",
            "10.0.0.5:11434": "http://10.0.0.5:11434",
            "https://example.com/": "https://example.com",
            "  host:1/ ": "http://host:1",
        }
        for value, want in cases.items():
            with self.subTest(value=value):
                env = {} if value is None else {"OLLAMA_HOST": value}
                with mock.patch.dict("os.environ", env, clear=True):
                    self.assertEqual(ollama_base_url(), want)


if __name__ == "__main__":
    unittest.main()
