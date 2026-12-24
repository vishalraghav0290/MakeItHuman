"""Exercise the CLI on frozen examples and their saved outputs, without a network."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from typer.testing import CliRunner

from src.cli import app
from src.detector import AcademicAIDetector
from src.evaluation import claim_changes, _integrity
from src.humanizer import AcademicHumanizer

HERE = Path(__file__).resolve().parent


def run():
    runner = CliRunner()
    editor = AcademicHumanizer(AcademicAIDetector())
    texts = (HERE.parent / "neural/new_samples.txt").read_text(encoding="utf8").strip().split("\n\n")
    texts.append((HERE / "sample.txt").read_text(encoding="utf8").strip())
    if len(texts) != 13:
        raise ValueError("Expected exactly 13 examples")
    checks = changed = 0
    with TemporaryDirectory() as root:
        for i, text in enumerate(texts):
            a, b, c = [Path(root) / f"{i}-{stage}.txt" for stage in ("source", "edit", "repeat")]
            a.write_text(text, encoding="utf8")
            for args in (["scan", a, "--suggestions"], ["humanize", a, "-o", b],
                         ["scan", b], ["compare", a, b], ["humanize", b, "-o", c]):
                result = runner.invoke(app, list(map(str, args)) + ["--neural"], terminal_width=120)
                if result.exit_code or not all(k in result.output for k in ("TextCNN", "Combined")):
                    raise ValueError(f"Command {args[0]} failed on example {i}") from result.exception
                checks += 1
            saved = b.read_text(encoding="utf8")
            if a.read_text(encoding="utf8") != text or saved != editor.humanize(text):
                raise ValueError(f"Unexpected saved text on example {i}")
            if saved != c.read_text(encoding="utf8"):
                raise ValueError(f"Unstable edit on example {i}")
            if _integrity(text, saved) or claim_changes(text, saved):
                raise ValueError(f"Review changes on example {i}")
            changed += saved != text
    return {"texts": len(texts), "invocations": checks, "changed": changed}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
