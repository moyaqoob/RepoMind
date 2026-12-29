import json
import os
import unittest
from unittest.mock import patch
from urllib.request import Request

from ingest.summarize import SYSTEM, gen_provider, summarize_code


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode()

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class SummarizeCodeTest(unittest.TestCase):
    def test_summarize_code_uses_ollama_and_system_prompt(self) -> None:
        captured: dict = {}

        def fake_urlopen(request: Request, timeout: float = 0) -> _FakeResponse:
            captured["url"] = request.full_url
            captured["body"] = json.loads(request.data.decode())
            return _FakeResponse({"message": {"content": "Saves a user to the database."}})

        env = {
            "GEN_PROVIDER": "ollama",
            "GEN_MODEL": "qwen2.5-coder:3b",
            "OLLAMA_HOST": "http://127.0.0.1:11434",
        }
        with patch.dict(os.environ, env), patch("urllib.request.urlopen", fake_urlopen):
            summary = summarize_code({"code": "def save_user(db, user):\n    db.insert(user)"})

        self.assertEqual(summary, "Saves a user to the database.")
        self.assertEqual(captured["url"], "http://127.0.0.1:11434/api/chat")
        self.assertEqual(captured["body"]["model"], "qwen2.5-coder:3b")
        self.assertEqual(
            captured["body"]["messages"][0],
            {"role": "system", "content": SYSTEM},
        )
        self.assertIn("def save_user", captured["body"]["messages"][1]["content"])

    def test_gen_provider_keeps_gemini_available(self) -> None:
        with patch.dict(os.environ, {"GEN_PROVIDER": "gemini"}):
            self.assertEqual(gen_provider(), "gemini")
        with patch.dict(os.environ, {"GEN_PROVIDER": "ollama"}):
            self.assertEqual(gen_provider(), "ollama")


if __name__ == "__main__":
    unittest.main()
