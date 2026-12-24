"""Typer + Rich CLI entry point for doc-humanizer-cli."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from src.detector import AcademicAIDetector
from src.handlers.base import body_blocks
from src.handlers.docx_handler import DocxHandler
from src.handlers.pdf_handler import PDFHandler
from src.handlers.text_handler import TextHandler
from src.humanizer import AcademicHumanizer, HumanizationResult

app = typer.Typer(
    name="doc-humanizer",
    help="Inspect English prose and revise academic documents locally.",
    add_completion=False,
    invoke_without_command=True,
    no_args_is_help=False,
)
console = Console()
HANDLERS = {".pdf": PDFHandler, ".docx": DocxHandler, ".txt": TextHandler}


def _validate_paths(input_path: Path, output_path: Path | None = None) -> tuple[str, Path]:
    if not input_path.exists() or not input_path.is_file():
        console.print(f"[bold red]Error:[/bold red] Input file not found: '{input_path}'")
        raise typer.Exit(code=1)

    in_ext = input_path.suffix.lower()
    if in_ext not in HANDLERS:
        console.print(
            f"[bold red]Error:[/bold red] Unsupported file format '{in_ext}'. "
            f"Only {', '.join(sorted(HANDLERS))} are supported."
        )
        raise typer.Exit(code=1)

    resolved_out = output_path or input_path.with_name(f"{input_path.stem}_humanized{in_ext}")
    if resolved_out.suffix.lower() != in_ext:
        console.print(
            f"[bold red]Strict Format Parity Violation:[/bold red] Input is '{in_ext}' "
            f"but output was specified as '{resolved_out.suffix}'. Output MUST be '{in_ext}'."
        )
        raise typer.Exit(code=1)

    if resolved_out.resolve() == input_path.resolve() or (resolved_out.exists() and resolved_out.samefile(input_path)):
        raise typer.BadParameter("Choose an output path different from the input.")
    return in_ext, resolved_out


def _document_metrics(detector, blocks):
    body = body_blocks((text, True) for text in blocks)
    return detector.score_document([text for text, include in body if include])


def _neural_report(table, *texts):
    from src.neural import default_scorer

    scores = [default_scorer().score(text) for text in texts]
    for name, key in [("MLP", "mlp"), ("TextCNN", "cnn"), ("Combined", "combined")]:
        table.add_row(name, *[f"{getattr(s, key):.4f}" if s else "N/A" for s in scores])
    table.add_row("Assessment", *[s.assessment if s else "Insufficient English prose" for s in scores])
    table.caption = ("Similarity to generated training examples (0–1). English abstracts only. "
                     "Scores cannot establish authorship.")


@app.command("scan")
def scan_command(
    input_path: Annotated[Path, typer.Argument(help="Path to .pdf, .docx or UTF-8 .txt file.")],
    threshold: Annotated[float, typer.Option("--threshold", "-t", min=0, max=100, help="Local phrase coverage threshold, in percent.")] = 15.0,
    neural: Annotated[bool, typer.Option("--neural", help="Compare English abstracts with two offline neural models.")] = False,
    suggestions: Annotated[bool, typer.Option("--suggestions", help="Preview prose edits, including ones that may not fit the layout.")] = False,
    model_dir: Annotated[Optional[Path], typer.Option("--hc3-model", help="Local HC3 ONNX model directory.")] = None,
) -> None:
    """Measure local phrase coverage in eligible prose."""
    ext, _ = _validate_paths(input_path)
    detector = AcademicAIDetector()
    handler = HANDLERS[ext](detector)
    try:
        blocks = handler.extract_blocks(input_path)
    except UnicodeDecodeError as exc:
        raise typer.BadParameter("Save plain text as UTF-8 and try again.") from exc
    doc_metrics = _document_metrics(detector, blocks)

    table = Table(title=f"Local style report: {input_path.name}", header_style="bold magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Score / Value", justify="right")
    table.add_row("Words matching listed phrases", f"{doc_metrics.matched_word_count} / {doc_metrics.word_count}")
    coverage = f"{doc_metrics.style_score:.1f}%" if doc_metrics.has_prose else "N/A"
    table.add_row("Phrase coverage", coverage, style="yellow" if doc_metrics.style_score > threshold else None)
    table.add_row("Matched phrases", ", ".join(doc_metrics.flagged_phrases) or "None")
    if neural:
        _neural_report(table, doc_metrics.text)
    if model_dir is not None:
        from src.model_score import score_hc3
        try:
            score, windows = score_hc3(doc_metrics.text, model_dir)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--hc3-model") from exc
        table.add_row("HC3 ChatGPT class score (0–1)", f"{score:.4f}" if score is not None else "N/A")
        table.add_row("Model windows", str(windows))
    console.print(table)
    if suggestions:
        editor = AcademicHumanizer(detector)
        count = 0
        for i, (text, eligible) in enumerate(body_blocks((t, True) for t in blocks), 1):
            if not eligible:
                continue
            result = editor.humanize_paragraph(text)
            if result.modified:
                count += 1
                console.print(f"Block {i} · wording preview", style="bold")
                console.print("- " + text, markup=False, highlight=False)
                console.print("+ " + result.humanized_text, markup=False, highlight=False)
        console.print(f"{count} suggested blocks. Check the wording and layout before applying edits.")


@app.command("compare")
def compare_command(
    source: Annotated[Path, typer.Argument(help="Original text, Word document or PDF.")],
    revision: Annotated[Path, typer.Argument(help="A revision from any editor.")],
    neural: Annotated[bool, typer.Option("--neural", help="Compare offline abstract scores.")] = False,
) -> None:
    """Review two drafts locally. Neither file is modified."""
    from src.evaluation import _integrity, claim_changes

    detector = AcademicAIDetector()
    drafts = []
    for path in (source, revision):
        ext, _ = _validate_paths(path)
        try:
            blocks = HANDLERS[ext](detector).extract_blocks(path)
        except UnicodeDecodeError as exc:
            raise typer.BadParameter("Save plain text as UTF-8 and try again.") from exc
        if not any(t.strip() for t in blocks):
            raise typer.BadParameter(f"No readable text in {path.name}. Check whether OCR is needed.")
        drafts.append((_document_metrics(detector, blocks), blocks))
    # Keep raw blocks for evidence checks, even if a heading or reference was
    # excluded from model scoring. Ignore extraction-only line wrapping.
    left, right = (" ".join(" ".join(blocks).split()) for _, blocks in drafts)
    table = Table(title="Draft comparison")
    table.add_column("Metric")
    table.add_column("Original", justify="right")
    table.add_column("Revision", justify="right")
    table.add_row("Words (all blocks)", str(len(left.split())), str(len(right.split())))
    table.add_row("Phrase coverage", *[f"{metrics.style_score:.1f}%" if metrics.has_prose else "N/A"
                                      for metrics, _ in drafts])
    if neural:
        _neural_report(table, *(metrics.text for metrics, _ in drafts))
    console.print(table)
    warnings = {**_integrity(left, right), **claim_changes(left, right)}
    if warnings:
        for key, details in warnings.items():
            console.print("Review " + key.replace("_", " "), style="yellow")
            for label, values in details.items():
                preview = ", ".join(values[:8]) or "none"
                if len(values) > 8:
                    preview += f" … ({len(values)} total)"
                console.print(f"  {label.capitalize()}  {preview}", markup=False, highlight=False)
    else:
        console.print("No tracked markers changed.")
    console.print("Check the meaning manually. These checks can miss changes or flag valid paraphrases.")


@app.command("humanize")
def humanize_command(
    input_path: Annotated[Path, typer.Argument(help="Input .pdf, .docx or UTF-8 .txt file.")],
    output_path: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output path (defaults to <name>_humanized.<ext>)."),
    ] = None,
    threshold: Annotated[float, typer.Option("--threshold", "-t", min=0, max=100, help="Local phrase coverage threshold, in percent.")] = 15.0,
    max_loops: Annotated[int, typer.Option("--max-loops", "-l", min=0, help="Maximum candidate evaluations per paragraph.")] = 4,
    neural: Annotated[bool, typer.Option("--neural", help="Show offline model scores before and after editing.")] = False,
    style: Annotated[str, typer.Option("--style", "-s")] = "academic",
) -> None:
    """Save conservative prose edits in a separate document."""
    ext, resolved_output = _validate_paths(input_path, output_path)
    if style != "academic":
        raise typer.BadParameter("The supported style is academic.", param_hint="--style")
    detector = AcademicAIDetector()
    humanizer = AcademicHumanizer(
        detector=detector,
        threshold=threshold,
        max_loops=max_loops,
        style=style,
    )

    handler = HANDLERS[ext](detector, humanizer)
    console.print(f"Processing: [bold cyan]{input_path.name}[/bold cyan] -> [bold green]{resolved_output.name}[/bold green]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Reviewing prose...", total=1)

        def _update_bar(completed: int, total: int) -> None:
            progress.update(task_id, total=max(1, total), completed=completed)

        try:
            results: list[HumanizationResult] = handler.process_document(
                input_path=input_path,
                output_path=resolved_output,
                progress_callback=_update_bar,
            )
        except UnicodeDecodeError as exc:
            raise typer.BadParameter("Save plain text as UTF-8 and try again.") from exc

    before_doc = _document_metrics(detector, [r.original_text for r in results])
    after_doc = _document_metrics(detector, handler.extract_blocks(resolved_output))
    modified_count = sum(1 for r in results if r.modified)

    table = Table(title="Document comparison", header_style="bold cyan")
    table.add_column("Metric", style="bold white")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right")
    table.add_row("Matched phrase coverage", f"{before_doc.style_score:.1f}%" if before_doc.has_prose else "N/A", f"{after_doc.style_score:.1f}%" if after_doc.has_prose else "N/A")
    table.add_row("Burstiness", f"{before_doc.burstiness:.3f}" if before_doc.sentence_count > 1 else "N/A", f"{after_doc.burstiness:.3f}" if after_doc.sentence_count > 1 else "N/A")
    table.add_row("Distinct tokens (%)", f"{before_doc.perplexity_proxy:.1f}", f"{after_doc.perplexity_proxy:.1f}")
    if neural:
        _neural_report(table, before_doc.text, after_doc.text)
    console.print(table)

    console.print(
        Panel(
            f"[bold green]Success! Humanized document saved to:[/bold green]\n{resolved_output.resolve()}\n\n"
            f"[bold cyan]{modified_count} / {len(results)}[/bold cyan] blocks changed.",
            border_style="green",
        )
    )


@app.callback()
def launch(ctx: typer.Context) -> None:
    """Open the guided menu when no command was provided."""
    if ctx.invoked_subcommand is None:
        menu()


@app.command("menu")
def menu() -> None:
    """Choose an action interactively without remembering any options."""
    from src.menu import run_menu
    run_menu(console, HANDLERS, compare_command)


def main():
    app()


if __name__ == "__main__":
    app()
