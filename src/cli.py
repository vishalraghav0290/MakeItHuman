"""Typer + Rich CLI entry point for doc-humanizer-cli (v4.0)."""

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
from src.handlers.docx_handler import DocxHandler
from src.handlers.pdf_handler import PDFHandler
from src.humanizer import AcademicHumanizer, HumanizationResult

app = typer.Typer(
    name="doc-humanizer",
    help="Inspect English prose and revise academic documents locally.",
    add_completion=False,
)
console = Console()
SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


def _validate_paths(input_path: Path, output_path: Path | None = None) -> tuple[str, Path]:
    if not input_path.exists() or not input_path.is_file():
        console.print(f"[bold red]Error:[/bold red] Input file not found: '{input_path}'")
        raise typer.Exit(code=1)

    in_ext = input_path.suffix.lower()
    if in_ext not in SUPPORTED_EXTENSIONS:
        console.print(
            f"[bold red]Error:[/bold red] Unsupported file format '{in_ext}'. "
            f"Only {', '.join(sorted(SUPPORTED_EXTENSIONS))} are supported."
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


@app.command("scan")
def scan_command(
    input_path: Annotated[Path, typer.Argument(help="Path to .pdf or .docx file to scan.")],
    threshold: Annotated[float, typer.Option("--threshold", "-t", min=0, max=100, help="Local phrase coverage threshold, in percent.")] = 15.0,
    model_dir: Annotated[Optional[Path], typer.Option("--hc3-model", help="Local HC3 ONNX model directory.")] = None,
) -> None:
    """Measure local phrase coverage in eligible prose."""
    ext, _ = _validate_paths(input_path)
    detector = AcademicAIDetector()
    handler = DocxHandler(detector) if ext == ".docx" else PDFHandler(detector)
    blocks = handler.extract_blocks(input_path)
    doc_metrics = detector.score_document(blocks)

    table = Table(title=f"Local style report: {input_path.name}", header_style="bold magenta")
    table.add_column("Metric", style="bold")
    table.add_column("Score / Value", justify="right")
    table.add_row("Words matching listed phrases", f"{doc_metrics.matched_word_count} / {doc_metrics.word_count}")
    coverage = f"{doc_metrics.style_score:.1f}%" if doc_metrics.has_prose else "N/A"
    table.add_row("Phrase coverage", coverage, style="yellow" if doc_metrics.style_score > threshold else None)
    table.add_row("Matched phrases", ", ".join(doc_metrics.flagged_phrases) or "None")
    if model_dir is not None:
        from src.model_score import score_hc3
        try:
            score, windows = score_hc3(doc_metrics.text, model_dir)
        except ValueError as exc:
            raise typer.BadParameter(str(exc), param_hint="--hc3-model") from exc
        table.add_row("HC3 ChatGPT class score (0–1)", f"{score:.4f}" if score is not None else "N/A")
        table.add_row("Model windows", str(windows))
    console.print(table)


@app.command("humanize")
def humanize_command(
    input_path: Annotated[Path, typer.Argument(help="Input .pdf or .docx document path.")],
    output_path: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output path (defaults to <name>_humanized.<ext>)."),
    ] = None,
    threshold: Annotated[float, typer.Option("--threshold", "-t", min=0, max=100, help="Local phrase coverage threshold, in percent.")] = 15.0,
    max_loops: Annotated[int, typer.Option("--max-loops", "-l", min=0, help="Maximum candidate evaluations per paragraph.")] = 4,
    style: Annotated[str, typer.Option("--style", "-s")] = "academic",
) -> None:
    """Apply conservative edits to a PDF or DOCX."""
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

    handler = DocxHandler(detector, humanizer) if ext == ".docx" else PDFHandler(detector, humanizer)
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

        results: list[HumanizationResult] = handler.process_document(
            input_path=input_path,
            output_path=resolved_output,
            progress_callback=_update_bar,
        )

    before_doc = detector.score_document([r.original_text for r in results])
    after_doc = detector.score_document(handler.extract_blocks(resolved_output))
    modified_count = sum(1 for r in results if r.modified)

    table = Table(title="Before vs. After Telemetry", header_style="bold cyan")
    table.add_column("Metric", style="bold white")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right")
    table.add_row("Matched phrase coverage", f"{before_doc.style_score:.1f}%" if before_doc.has_prose else "N/A", f"{after_doc.style_score:.1f}%" if after_doc.has_prose else "N/A")
    table.add_row("Burstiness", f"{before_doc.burstiness:.3f}" if before_doc.sentence_count > 1 else "N/A", f"{after_doc.burstiness:.3f}" if after_doc.sentence_count > 1 else "N/A")
    table.add_row("Distinct tokens (%)", f"{before_doc.perplexity_proxy:.1f}", f"{after_doc.perplexity_proxy:.1f}")
    table.add_row("Active Rewrites", f"{len(results)} total blocks", f"[bold green]{modified_count} / {len(results)} rewritten[/bold green]")
    console.print(table)

    console.print(
        Panel(
            f"[bold green]Success! Humanized document saved to:[/bold green]\n{resolved_output.resolve()}\n\n"
            f"Active Rewrites: [bold cyan]{modified_count} / {len(results)}[/bold cyan] blocks/paragraphs modified.",
            border_style="green",
        )
    )


def main():
    app()


if __name__ == "__main__":
    app()
