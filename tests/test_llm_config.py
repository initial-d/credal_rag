from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from oesc_rag.llm import LLMConfig, make_client


class LLMConfigurationTests(unittest.TestCase):
    def test_repository_config_cannot_supply_api_key(self) -> None:
        config_text = """
api:
  api_key: must-not-be-used
  base_url: https://api.example.com/v1
  timeout: 17
  max_retries: 2
"""
        with tempfile.TemporaryDirectory() as directory:
            config_path = Path(directory) / "config.yaml"
            config_path.write_text(config_text, encoding="utf-8")
            environment = {
                "OPENAI_API_KEY": "environment-only-key",
                "OPENAI_BASE_URL": "https://example.invalid/v1",
            }
            captured: dict[str, object] = {}

            def fake_client(config: LLMConfig, cache_dir: str | None = None) -> object:
                captured["config"] = config
                captured["cache_dir"] = cache_dir
                return object()

            with patch.dict(os.environ, environment, clear=True):
                with patch("oesc_rag.llm.LLMClient", side_effect=fake_client):
                    make_client(cache_dir=None, config_path=str(config_path))

        config = captured["config"]
        self.assertIsInstance(config, LLMConfig)
        assert isinstance(config, LLMConfig)
        self.assertEqual(config.api_key, "environment-only-key")
        self.assertEqual(config.base_url, "https://example.invalid/v1")
        self.assertEqual(config.timeout, 17)
        self.assertEqual(config.max_retries, 2)


if __name__ == "__main__":
    unittest.main()
