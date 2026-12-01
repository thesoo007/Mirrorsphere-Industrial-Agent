from __future__ import annotations

import os
from pathlib import Path
import unittest
from unittest.mock import patch

from src.llm_client import load_config


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parent.parent

    def test_example_config_contains_no_credentials(self) -> None:
        with patch.dict(
            os.environ,
            {"AGENT_CONFIG": str(self.root / "config.example.yaml")},
            clear=False,
        ):
            config = load_config()

        self.assertEqual(config["llm"]["api_key"], "")
        self.assertEqual(config["vision"]["api_key"], "")
        self.assertEqual(config["unity"]["token"], "")

    def test_environment_overrides_credentials(self) -> None:
        with patch.dict(
            os.environ,
            {
                "AGENT_CONFIG": str(self.root / "config.example.yaml"),
                "DEEPSEEK_API_KEY": "test-llm-key",
                "ZHIPU_API_KEY": "test-vision-key",
                "AGENT_TOKEN": "test-agent-token",
            },
            clear=False,
        ):
            config = load_config()

        self.assertEqual(config["llm"]["api_key"], "test-llm-key")
        self.assertEqual(config["vision"]["api_key"], "test-vision-key")
        self.assertEqual(config["unity"]["token"], "test-agent-token")


if __name__ == "__main__":
    unittest.main()
