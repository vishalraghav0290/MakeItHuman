"""Keyboard-friendly terminal workflow. No network or accounts are used here."""
from __future__ import annotations

from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import click
from rich.panel import Panel
from rich.text import Text

from src.detector import AcademicAIDetector
from src.handlers.base import body_blocks
from src.humanizer import AcademicHumanizer


DEMO = (
    "In order to check the route, we made use of 24 evening observations. "
    "The bus left early six times. We did not record how many people missed it. "
    "A student who reached the stop on time could still miss the last bus. "
    "Next week we will compare the timetable at the library with the one at the stop."
)


def _ask(console, prompt):
    console.print(prompt, style="bold cyan", end="  ", markup=False)
    return input().strip()


def _path(value):
    """Accept quoted paths, Finder drag-and-drop escaping and Windows paths."""
    if len(value) > 1 and value[0] == value[-1] and value[0] in ("'", '"'):
        value = value[1:-1]
    elif sys.platform != "win32" and "\\" in value and not Path(value).exists():
        try:
            parts = shlex.split(value)
            if len(parts) == 1:
                value = parts[0]
        except ValueError:
            pass
    return Path(value).expanduser()


def _pick():
    """Try the platform file dialog. A text-only terminal still supports paths."""
    if sys.platform == "darwin":
        result = subprocess.run(
            ["osascript", "-e", 'POSIX path of (choose file with prompt "Choose a Word, PDF or text file")'],
            text=True, capture_output=True,
        )
        return result.stdout.strip()
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        return ""
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            return filedialog.askopenfilename(filetypes=[("Documents", "*.docx *.pdf *.txt"),
                                                         ("All files", "*")], parent=root)
        finally:
            root.destroy()
    except tk.TclError:
        return ""


def _choose(console, handlers, heading):
    console.print(heading, style="bold")
    console.print("Drag a PDF, Word (.docx) or text file here, or paste its path.")
    console.print("F  Open file picker     Enter  Back", style="dim")
    while True:
        value = _ask(console, "File")
        if not value:
            return None
        if value.casefold() == "f":
            value = _pick()
            if not value:
                console.print("No file selected. You can also drag a file here.")
                continue
            path = Path(value)
        else:
            path = _path(value)
        if not path.is_file():
            console.print("I couldn't find that file. Try dragging it here again.", style="yellow")
        elif path.suffix.lower() not in handlers:
            console.print("Choose a .pdf, .docx or .txt file.", style="yellow")
        else:
            return path


def _save_copy(handler, source, destination):
    """Render in private first. Create a new file exclusively, even on concurrent saves."""
    with TemporaryDirectory() as temp:
        staged = Path(temp) / source.name
        results = handler.process_document(source, staged)
        if not staged.stat().st_size or not handler.extract_blocks(staged):
            raise ValueError("The revised document could not be read.")
        for number in range(1, 10001):
            suffix = "" if number == 1 else f"_{number}"
            target = destination.with_name(f"{destination.stem}_revised{suffix}{destination.suffix}")
            try:
                out = target.open("xb")
            except FileExistsError:
                continue
            try:
                with out, staged.open("rb") as data:
                    shutil.copyfileobj(data, out)
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            return target, sum(r.modified for r in results)
    raise OSError("Too many copies in this folder.")


def _review(console, handlers, source, destination):
    from src.neural import default_scorer

    detector = AcademicAIDetector()
    editor = AcademicHumanizer(detector)
    handler = handlers[source.suffix.lower()](detector, editor)
    blocks = handler.extract_blocks(source)
    if not any(t.strip() for t in blocks):
        console.print("No readable text found. Scanned pages need text recognition (OCR).", style="yellow")
        return
    body = [t for t, keep in body_blocks((t, True) for t in blocks) if keep]
    metrics = detector.score_document(body)
    score = default_scorer().score(metrics.text)
    console.print("\nReview", style="bold cyan")
    console.print(f"{metrics.word_count} words of prose", markup=False)
    if score is None:
        console.print("AI check unavailable. It needs at least 50 words of familiar English prose.")
    elif score.windows > 1:
        console.print("AI check inconclusive. This is longer than a research abstract.")
    else:
        console.print("AI check — " + score.assessment)
        console.print("Trained on English research abstracts. This cannot establish who wrote a text.", style="dim")
    edits = []
    for text in body:
        result = editor.humanize_paragraph(text)
        if result.modified:
            edits.append(result)
    if not edits:
        console.print("No wording changes suggested. Your text is unchanged.", style="green")
        return
    console.print("\nSuggested wording", style="bold")
    for edit in edits[:3]:
        console.print(Text("  Before  ", style="yellow") + Text(edit.original_text.strip()))
        console.print(Text("  After   ", style="green") + Text(edit.humanized_text.strip()))
    if len(edits) > 3:
        console.print(f"Showing 3 of {len(edits)} suggested blocks.")
    if source.suffix.lower() != ".txt":
        console.print("Some edits may be skipped to preserve the document layout.")
    console.print("Save a new copy in " + str(destination.parent.resolve()), markup=False, highlight=False)
    while True:
        choice = _ask(console, "S  Save a copy     Enter  Back").casefold()
        if not choice:
            return
        if choice == "s":
            with console.status("Saving your copy…"):
                target, changes = _save_copy(handler, source, destination)
            console.print("Saved", style="bold green")
            console.print(str(target.resolve()), markup=False, highlight=False)
            if not changes:
                console.print("The layout prevented the suggested changes. This copy has the original wording.")
            return
        console.print("Type S to save, or press Enter to return.")


def _paste(console):
    console.print("Paste your text. Finish with a line containing only END.", style="bold")
    lines = []
    while True:
        line = input()
        if line.strip() == "END":
            return "\n".join(lines)
        lines.append(line)


def run_menu(console, handlers, compare):
    console.print(Panel(
        "[bold]MakeItHuman[/bold]\nReview writing on this computer. Your files stay local.",
        border_style="cyan", expand=False, padding=(0, 2),
    ))
    while True:
        try:
            console.print("\n[bold cyan]1[/]  Review a file and save a copy")
            console.print("[bold cyan]2[/]  Paste text")
            console.print("[bold cyan]3[/]  Compare two drafts")
            console.print("[bold cyan]4[/]  Try an example")
            console.print("[bold cyan]Q[/]  Quit")
            choice = _ask(console, "Choose 1–4 or Q").casefold()
            if choice in ("q", "quit", "0"):
                return
            if choice == "1":
                source = _choose(console, handlers, "Choose a document")
                if source:
                    _review(console, handlers, source, source)
            elif choice in ("2", "4"):
                text = _paste(console) if choice == "2" else DEMO
                if not text.strip():
                    console.print("No text entered. Nothing was saved.")
                    continue
                with TemporaryDirectory() as temp:
                    source = Path(temp) / ("pasted.txt" if choice == "2" else "example.txt")
                    source.write_bytes(text.encode("utf8"))
                    _review(console, handlers, source, Path.cwd() / source.name)
            elif choice == "3":
                first = _choose(console, handlers, "Choose the original")
                if first:
                    second = _choose(console, handlers, "Choose the revision")
                    if second:
                        compare(first, second)
            else:
                console.print("Enter a number from 1 to 4, or Q to quit.", style="yellow")
        except (KeyboardInterrupt, EOFError):
            console.print("\nClosing MakeItHuman.")
            return
        except UnicodeDecodeError:
            console.print("Save the text file as UTF-8, then open it again.", style="yellow")
        except PermissionError:
            console.print("Check file permissions or move the file to a writable folder.", style="yellow")
        except click.BadParameter as exc:
            console.print(exc.message, style="yellow", markup=False)
        except Exception as exc:
            # Document libraries raise several incompatible errors on broken or
            # encrypted files. Keep the menu usable and provide a diagnostic.
            console.print("Couldn't finish. Check the file opens and isn't password protected.", style="yellow")
            console.print(f"{type(exc).__name__}  {exc}", markup=False, highlight=False)
