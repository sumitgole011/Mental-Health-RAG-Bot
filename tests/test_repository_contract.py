"""Static checks only; external Groq, embedding and TTS services are not exercised."""
import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class RepositoryContractTests(unittest.TestCase):
    def test_python_entrypoints_parse(self):
        for name in ("app.py", "speaking_bot.py"):
            with self.subTest(name=name):
                ast.parse((ROOT / name).read_text(encoding="utf-8"))

    def test_knowledge_folder_and_loader_match(self):
        self.assertTrue((ROOT / "Doc").is_dir())
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("load_chunks(knowledge_directory)", source)
        self.assertFalse("Peoject_2/Doc" in source)

    def test_no_literal_groq_token_in_main_app(self):
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("gsk_", source)

    def test_requirements_are_exactly_pinned(self):
        for name in ("requirements.txt", "requirements-retrieval-test.txt",
                     "requirements-evaluation.txt"):
            lines = [line.strip() for line in
                     (ROOT / name).read_text(encoding="utf-8").splitlines()
                     if line.strip() and not line.strip().startswith("#")]
            self.assertTrue(lines, name)
            for line in lines:
                with self.subTest(file=name, requirement=line):
                    self.assertRegex(line, r"^[A-Za-z0-9_.-]+(\[[^\]]+\])?==[^;\s]+$")

    def test_env_example_covers_app_settings_without_a_secret(self):
        entries = dict(
            line.split("=", 1) for line in
            (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        self.assertEqual(entries.get("GROQ_API_KEY"), "")
        self.assertIn("GROQ_MODEL", entries)
        self.assertIn("ENABLE_TTS", entries)

if __name__ == "__main__":
    unittest.main()

