import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from run import load_local_env


class RunTests(unittest.TestCase):
    def test_load_local_env_reads_dotenv_without_overwriting_existing_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dotenv_path = Path(tmp_dir) / ".env"
            dotenv_path.write_text(
                "\n".join(
                    [
                        "# comment",
                        "GEMINI_API_KEY=file_value",
                        "export EXTRA_FLAG=1",
                    ]
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"GEMINI_API_KEY": "shell_value"}, clear=False):
                loaded = load_local_env(dotenv_path)
                self.assertEqual(loaded, 1)
                self.assertEqual(os.environ["GEMINI_API_KEY"], "shell_value")
                self.assertEqual(os.environ["EXTRA_FLAG"], "1")

    def test_load_local_env_returns_zero_for_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_path = Path(tmp_dir) / ".env"
            loaded = load_local_env(missing_path)
            self.assertEqual(loaded, 0)
