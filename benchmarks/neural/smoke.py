"""Exercise the installed executable on each new sample from outside the checkout."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def run(command, model):
    samples = Path(__file__).with_name("new_samples.txt").read_text(encoding="utf8").strip().split("\n\n")
    if len(samples) != 12:
        raise ValueError("Expected 12 generated samples")
    checks = changed = 0
    with TemporaryDirectory() as tmp:
        for i, passage in enumerate(samples, 1):
            source = Path(tmp) / f"sample-{i}.txt"
            target = source.with_name(f"revised-{i}.txt")
            source.write_text(passage, encoding="utf8")
            tasks = [["scan", source, "--suggestions"],
                     ["humanize", source, "--output", target],
                     ["scan", target]]
            for args in tasks:
                args.append("--neural")
                if i == 1 and model and args[0] == "scan":
                    args.extend(["--hc3-model", model.resolve()])
                result = subprocess.run([command, *args], cwd=tmp, check=True, timeout=60,
                                        capture_output=True, text=True, env=dict(os.environ, COLUMNS="120"))
                expected = ["Combined", "MLP", "TextCNN"]
                if "--hc3-model" in args:
                    expected.append("HC3")
                if any(key not in result.stdout for key in expected) or "Insufficient" in result.stdout:
                    raise ValueError(f"Missing results for sample {i} in {args[0]}")
                if source.read_text(encoding="utf8") != passage:
                    raise ValueError(f"Source overwritten on sample {i}")
                checks += 1
            if not target.stat().st_size:
                raise ValueError(f"Empty output for sample {i}")
            changed += target.read_text(encoding="utf8") != passage
    return {"samples": len(samples), "commands_passed": checks, "samples_edited": changed,
            "hc3_comparisons": 2 if model else 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--command", default="doc-humanizer", help="Executable name or absolute path")
    parser.add_argument("--hc3", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.command, args.hc3), indent=2))
