"""End-to-end menu inputs, cancellations and copy safety."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from docx import Document
from typer.testing import CliRunner

from src.cli import app
from src.menu import DEMO


class GuidedMenuTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.runner = CliRunner()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.folder)

    def run_menu(self, entries, args=()):
        result = self.runner.invoke(app, list(args), input="\n".join([*entries, "q", ""]),
                                    terminal_width=100)
        self.assertEqual(result.exit_code, 0, (result.output, result.exception))
        return result.output

    def test_no_arguments_example_and_cancel(self):
        output = self.run_menu(["4", ""])
        self.assertIn("MakeItHuman", output)
        self.assertIn("To check the route", output)
        self.assertFalse(list(Path.cwd().iterdir()))

    def test_menu_command_invalid_choices_and_blank_paste(self):
        output = self.run_menu(["99", "1", "", "2", "END"], ["menu"])
        self.assertIn("Enter a number", output)
        self.assertIn("No text entered", output)

    def test_dragged_text_path_and_no_clobber(self):
        source = self.folder / "draft [one].txt"
        source.write_text(DEMO, encoding="utf8")
        old = self.folder / "draft [one]_revised.txt"
        old.write_text("existing", encoding="utf8")
        output = self.run_menu(["1", str(source).replace(" ", "\\ "), "s"])
        self.assertIn("Saved", output)
        self.assertEqual(old.read_text(), "existing")
        self.assertEqual(source.read_text(), DEMO)
        self.assertIn("To check", (self.folder / "draft [one]_revised_2.txt").read_text())

    def test_file_picker_cancel_and_word_output(self):
        source = self.folder / "first.docx"
        word = Document()
        word.add_paragraph(DEMO)
        word.save(source)
        before = source.read_bytes()
        with patch("src.menu._pick", side_effect=["", str(source)]):
            output = self.run_menu(["1", "f", "f", "s"])
        self.assertIn("No file selected", output)
        self.assertEqual(source.read_bytes(), before)
        self.assertIn("To check", Document(self.folder / "first_revised.docx").paragraphs[0].text)

    def test_paste_empty_lines_and_save(self):
        output = self.run_menu(["2", DEMO, "", "No other changes.", "END", "s"])
        self.assertIn("Saved", output)
        self.assertIn("\n\nNo other changes.", Path("pasted_revised.txt").read_text())
        self.assertFalse(Path("pasted.txt").exists())

    def test_quoted_paths_compare_drafts(self):
        a, b = self.folder / "my first.txt", self.folder / "second.txt"
        a.write_text("The bus left early.")
        b.write_text("The bus left late.")
        output = self.run_menu(["3", f'"{a}"', str(b)])
        self.assertIn("Review direction", output)
        self.assertEqual(len(list(self.folder.iterdir())), 2)

    def test_bad_file_recovery(self):
        bad = self.folder / "bad.txt"
        bad.write_bytes(b"\xff")
        other = self.folder / "bad.csv"
        other.write_text("1,2,3")
        out = self.run_menu(["1", str(self.folder / "missing"), str(other), str(bad), "4", ""])
        self.assertIn("couldn't find", out)
        self.assertIn("Choose a .pdf", out)
        self.assertIn("UTF-8", out)
        self.assertIn("To check", out)

    def test_eof_exits_without_looping(self):
        result = self.runner.invoke(app, [], input="")
        self.assertEqual(result.exit_code, 0)
        self.assertIn("Closing", result.output)
