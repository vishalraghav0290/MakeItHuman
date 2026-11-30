# MakeItHuman

Scan and edit English research prose in Word and PDF files. The scan shows which listed phrases occurred and how many eligible words they covered. The percentage describes wording only. Authorship and Turnitin outcomes require independent evidence.

## Run locally

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
doc-humanizer scan paper.docx
doc-humanizer humanize paper.docx -o paper_revised.docx
doc-humanizer scan paper_revised.docx
```

The editor tests bounded, deterministic substitutions against the original. For example, “in order to measure” can become “to measure.” It keeps the original when a candidate fails its checks. Review edits in context, especially scientific claims and document layout. Scanned image-only PDFs require OCR before analysis.

## Evaluate changes

Run the fixed examples and regression tests from the repository root.

```sh
python -m src.evaluation benchmarks/examples.jsonl
python -m unittest discover -s tests
```

[Evaluation instructions and independent report format](benchmarks/README.md)

## Optional independent neural score

```sh
python -m pip install -e '.[model]'
hf download onnx-community/chatgpt-detector-roberta-ONNX tokenizer.json onnx/model_quantized.onnx --revision 5e322d03f252be8c091b9d39189cd22269c95192 --local-dir hc3-model
doc-humanizer scan paper.docx --hc3-model hc3-model
```

Inference runs locally. The model learned from human and ChatGPT answers in the HC3 dataset. For long inputs, the CLI averages its ChatGPT class scores over non-overlapping windows, weighted by content tokens. Its behavior on academic papers or newer generators can differ substantially.

## Benchmark results

On 300 held-out pairs of human and GPT-4o scientific abstracts, an independent classifier flagged 299 generated originals, 296 after the legacy editor, and 299 after the revised editor. It flagged one human original. This revision improves measurement and document handling. The benchmark shows no improvement in evading this classifier.

- [Scientific abstract benchmark and reproduction commands](benchmarks/scientific/README.md)
- [Historical abstracts and matched generated samples](benchmarks/independent/)
