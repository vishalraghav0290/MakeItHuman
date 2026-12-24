"""A dependency graph for checking independent edit paths and repeated passes."""
from collections import Counter
from graphlib import TopologicalSorter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.detector import AcademicAIDetector
from src.evaluation import _integrity, _rewritten
from src.handlers.base import rewrite_blocks
from src.handlers.text_handler import TextHandler
from src.humanizer import AcademicHumanizer


def examples():
    forms = ["#{}", "%{}%", "+{}", "a::{}", "{}::test", "{} (x)", "{}\t(x)", "@{}",
             "{}.py", "{}@example.org", "https://example.org/{}", "“{}”", "({})",
             "[{}]", "$x_{{{}}}$", "args.{}", "non-{}", "{}_v2", "flag={}", "'{}'"]
    for word in ("utilize", "utilise", "utilized", "utilising", "utilizes", "utilises"):
        for index, form in enumerate(forms):
            literal = form.format(word)
            text = f"We utilize the label {literal} in order to compare 24 samples [12]."
            yield f"protected-{index:02}", text, f"We use the label {literal} to compare 24 samples [12]."
    for word in ("utılıze", "utİlize", "utiliſe"):
        text = f"We {word} a sensor in order to measure the current."
        yield "unicode", text, text.replace("in order to", "to")
    for nl in ("\n", "\r\n", "\r"):
        for fence in ("~~~", chr(96) * 3, "~~~~"):
            for extra in ("", "References", "Appendix A"):
                code = nl.join([fence + "text", "", "We utilize a name.", extra, "", fence])
                text = nl.join(["We utilize a sensor.", code, "We utilize a lens."])
                expected = nl.join(["We use a sensor.", code, "We use a lens."])
                yield "code", text, expected
        text = nl.join(["We utilize a sensor.", "References", "We utilize a name.",
                        "Appendix A", "We utilize a lens."])
        yield "sections", text, text.replace("utilize a sensor", "use a sensor").replace("utilize a lens", "use a lens")


def run():
    detector = AcademicAIDetector()
    editor = AcademicHumanizer(detector)
    handler = TextHandler(detector, editor)
    cases = list(examples())
    failures = Counter()
    errors = Counter()
    failed_cases = []
    with TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "source.txt", Path(tmp) / "saved.txt"

        def saved(text):
            a.write_bytes(text.encode("utf-8-sig"))
            handler.process_document(a, b)
            if a.read_bytes() != text.encode("utf-8-sig"):
                raise AssertionError("Source changed")
            return b.read_bytes().decode("utf-8-sig")

        def by_line(text, workers):
            tasks = ((t, True) for t in text.splitlines(keepends=True))
            return "".join(r.humanized_text for r in rewrite_blocks(tasks, detector, editor, workers))

        graph = {"evaluate": ("source",), "saved": ("source",), "serial": ("source",),
                 "parallel": ("source",), "repeat": ("saved",), "markers": ("source", "saved")}
        functions = {"evaluate": lambda t: _rewritten(t, editor), "saved": saved, "repeat": saved,
                     "serial": lambda t: by_line(t, 1), "parallel": lambda t: by_line(t, 4),
                     "markers": _integrity}
        order = list(TopologicalSorter(graph).static_order())
        for n, (label, source, expected) in enumerate(cases):
            outputs = {"source": source}
            bad = []
            for node in order:
                if node == "source":
                    continue
                if not all(k in outputs for k in graph[node]):
                    bad.append(node + "_skipped")
                    continue
                try:
                    value = functions[node](*(outputs[k] for k in graph[node]))
                except Exception as exc:
                    errors[type(exc).__name__] += 1
                    bad.append(node + "_error")
                    continue
                outputs[node] = value
                target = {} if node == "markers" else outputs["saved"] if node == "repeat" else expected
                if value != target:
                    bad.append(node)
            if bad:
                failures.update(bad)
                failed_cases.append(n + 1)
    return {"cases": len(cases), "passed": len(cases) - len(failed_cases),
            "failures_by_path": dict(failures), "exceptions": dict(errors),
            "failed_cases": failed_cases}


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
    if result["failed_cases"]:
        raise SystemExit(1)
