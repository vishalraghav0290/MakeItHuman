# MakeItHuman

MakeItHuman reviews English research writing in Word, PDF and UTF-8 text files. It shows the proposed edits, keeps the source file intact and works offline.

For example, “We did not make use of the third measurement (Ng, 2019).” becomes “We did not use the third measurement (Ng, 2019).” The wording changes. The negation and citation stay in place.

## Start with one command

Open a terminal in the downloaded, unzipped project folder and run

```sh
python3 start.py
```

On a Mac, you can also double-click **Start.command** in the folder. On Windows, use `py start.py`. You need Python 3.9 or newer with venv and pip. The first launch installs the app in a private `.makeithuman` folder and needs an internet connection. Later launches reuse that setup until the source or Python version changes.

Press **4** and Enter for an example. Press **1** to review your own document. Drag it into the terminal, paste its path or type **F** for the file picker. Press **S** to save a separate copy beside the original. If `report_revised.docx` exists, the next copy becomes `report_revised_2.docx`.

| Key | What happens |
| --- | --- |
| 1 | Review a Word, PDF or UTF-8 text file and preview changes |
| 2 | Paste text, then type `END` on its own line. Saved copies go in the current folder |
| 3 | Compare two files without writing either one |
| 4 | Try a short example without bringing a file |
| Q | Quit from the main menu |

At the save prompt, press Enter to leave without writing a copy. The file picker needs a desktop environment. Paths work in a text-only terminal.

## Command-line options

If you already have the package installed, `makeithuman` or `doc-humanizer` opens the menu. You can also pass commands directly to `python3 start.py` or use the installed command as shown below.

```sh
doc-humanizer scan paper.docx --suggestions
doc-humanizer humanize paper.docx -o revised.docx
doc-humanizer compare paper.docx revised.docx
doc-humanizer scan abstract.txt --neural
```

- **Scan** counts words covered by a fixed phrase list. `--suggestions` shows the wording changes you could make without writing a file.
- **Humanize** tries short, deterministic substitutions. It skips many complex Word runs and PDF blocks to protect the layout. Compare the saved document with the source. A preview can include suggestions that cannot safely fit in the file.
- **Compare** checks two files locally, including drafts from another editor. It flags changes to numerical values, citations, quotations, negation, direction and uncertainty. It also highlights reordered values. These cues are a starting point for a manual review.
- **Neural** adds two bundled models and a combined score to any command. The models compare your wording with English abstract examples. They never choose which edits to apply.

Use selectable text in PDFs. Image-only pages need OCR. The text reader keeps the original line endings and UTF-8 byte order mark. Blank lines separate paragraphs. Standalone bibliography headings start a protected section.

## What the scores mean

Phrase coverage describes wording. A neural score describes resemblance to the training examples. Neither establishes who wrote a passage. Short or unfamiliar passages can return `N/A`, and scores for long documents are experimental.

The bundled model correctly separated 1,171 of 1,176 eligible texts on two familiar datasets at a forced 0.5 cutoff. **It missed all 12 newly written AI examples** in a separate test. The editor also left the number of generated abstracts flagged by an independent classifier unchanged at 299 of 300. There is no verified Turnitin result.

[Read the experiments, error counts, research sources and reproduction steps](benchmarks/neural/README.md)

[Read the latest checks against Humanize AI, QuillBot and Scribbr](benchmarks/reliability/README.md)

## Check a change

```sh
python -m unittest discover -s tests
python -m benchmarks.neural.edits
python -m benchmarks.reliability.check
python -m benchmarks.reliability.cli_check
python -m benchmarks.neural.smoke
python -m src.evaluation benchmarks/examples.jsonl
```

[Evaluation format](benchmarks/README.md) · [Earlier scientific benchmark](benchmarks/scientific/) · [Earlier ACL comparisons](benchmarks/independent/)

## Optional RoBERTa comparison

```sh
python -m pip install -e '.[model]'
hf download onnx-community/chatgpt-detector-roberta-ONNX tokenizer.json onnx/model_quantized.onnx --revision 5e322d03f252be8c091b9d39189cd22269c95192 --local-dir hc3-model
doc-humanizer scan abstract.txt --neural --hc3-model hc3-model
```

This separate model was trained on HC3 answers. It runs locally after the download. For long inputs the command averages class scores over non-overlapping windows weighted by content tokens.
