# What changed when we edited the same passage?

We wrote a fictional example about a bus that sometimes leaves early. The [original](sample.txt) describes 24 observations. The [MakeItHuman revision](revision.txt) removes seven words. Both describe the same unanswered question about walking time and early departures.

## External checks

We pasted only fictional text into the public web tools on 24 December 2026. No private documents or student submissions were used.

| Draft | Words | [Scribbr](https://www.scribbr.com/ai-detector/) AI-generated | [QuillBot](https://quillbot.com/ai-content-detector) AI-generated |
| --- | ---: | ---: | ---: |
| AI-written original | 120 | 0% | 0% |
| MakeItHuman | 113 | 0% | 0% |
| [Humanize AI](https://www.humanizeai.io/) free rewrite | 150 | Unconfirmed refresh | 0% |

Both tools also showed zero AI-refined text on the original and MakeItHuman drafts. Scribbr displayed zero for the third draft, but the display already showed zero before submission and a browser timeout prevented confirming a refresh. We excluded that reading. QuillBot’s separate humanizer remained at verification, so it supplied no rewrite.

Humanize AI labeled its own output human-written. Its last sentence asked whether the passenger or the bus was late. The original asked whether a slow walk or an **early departure** caused the missed bus. It also introduced the claim that the researchers posted the timetable. These are differences in the account of the events, even though the word counts and detector readings look plausible.

Scribbr and QuillBot missed the known origin of the initial text. The independent HC3 model scored the [original and MakeItHuman revision](scores.json) at 0.9720 and 0.9812 on its ChatGPT class. It scored the [Humanize AI rewrite](humanize-ai.json) at 0.9778. We saved a digest and the comparison results for that external output, without republishing its text. The warnings include changes in direction, uncertainty and number formatting. These are review prompts, not proof that every flagged change is an error. The bundled abstract model gave both very low scores. This passage is outside its intended research-abstract domain. These scales are not interchangeable. One example cannot rank the tools or establish the origin of a document.

**Turnitin was not run.** Its [AI report requires institutional or organizational access](https://helpcenter.turnitin.com/hc/en-us/articles/47025932834701-Do-individual-submission-credits-include-AI-Writing-Detection) and [at least 300 words of long-form prose](https://guides.turnitin.com/hc/en-us/articles/28234943089933-File-requirements-for-an-AI-Writing-Report). No eligible submission route was available. We did not submit a class assignment or infer a Turnitin score from any other service.

[Saved readings](observations.jsonl) are manual observations of the public interfaces. The services did not expose a detector version. Each observation is tied to a SHA-256 of the exact passage without its trailing file newline. The [replay](replay.py) verifies those hashes, rejects changed drafts and runs the local checks. It does not resubmit the text or refresh third-party results.

## Failure cases and fixes

We ran the same [153 generated cases](check.py) against the [merged version](https://github.com/vishalraghav0290/MakeItHuman/commit/0c8a193fbb1d527ec07e6e184ce9c2183375ee85) and this revision. These inputs target discovered bugs, so the pass rate is a regression measure.

| Required outcome | Previous | Revised |
| --- | ---: | ---: |
| All required paths passed for a case | [79 / 153](before.json) | [153 / 153](after.json) |
| Exceptions across individual paths | 8 | 0 |

The graph runs evaluation, file saving, single-worker editing and four-worker editing from the same input. The saved file feeds both a repeat edit and an evidence check. A case passes only if the four outputs match the expected wording, the input is intact, the second edit is stable and tracked evidence stays unchanged. A failed predecessor counts as a failed case. The per-path failure counts overlap.

The cases combine 120 identifier and literal contexts, three Unicode lookalikes, 27 fenced-code layouts and three reference sections. They exposed a Unicode lookup crash and edits inside hashtags, namespace-qualified names, spaced function calls and multiline code. The same section rules now apply to saved text, scan previews and evaluation.

The separate [13-document CLI check](cli_check.py) runs five commands per document. It compares direct and saved edits, reopens the files and checks that a second pass makes no further changes. Four documents changed. The 39 unit and integration tests and 20 fixed editing expectations also passed.

The [full detector comparison](../neural/results.json) and [six-paper checks](../neural/papers.json) reproduced the checked-in results. The editor left all 65 PDF pages unchanged. A separate integration test requires an actual PDF edit to survive reopening. The detector weights and thresholds were unchanged. The combined model still missed all 12 fresh generated research samples.

## Reproduce

From the project root, after installation, run the following commands. Only the last optional command needs the separately downloaded HC3 model.

```sh
python -m unittest discover -s tests
python -m benchmarks.neural.edits
python -m benchmarks.reliability.check
python -m benchmarks.reliability.cli_check
python -m benchmarks.reliability.replay
doc-humanizer compare benchmarks/reliability/sample.txt benchmarks/reliability/revision.txt --neural
python -m benchmarks.reliability.replay --hc3 hc3-model
```

To reproduce the previous result, use the new test harness against an isolated checkout of the previous source. Run the script directly so Python resolves the old source via PYTHONPATH.

```sh
base="$(mktemp -d)"
git archive 0c8a193fbb1d527ec07e6e184ce9c2183375ee85 | tar -x -C "$base"
PYTHONPATH="$base" python benchmarks/reliability/check.py
```

The old version returns a failing exit code by design. See the [full study instructions](../neural/README.md#reproduce-the-checks) for the public dataset downloads and model replay.
