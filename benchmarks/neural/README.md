# MakeItHuman experiments

Can the editor shorten awkward wording without touching evidence? Can two small models distinguish human and generated abstracts when the writing source changes? These are separate tests. No score feeds back into the editor.

## What changed in the editor

The previous version could change `utilize@example.org`, `utilize.py` or `utilize(value)` while shortening a sentence. The new version preserves those strings. It also handles forms such as “made use of” and “utilise” and keeps phrase matches within a paragraph.

| Check | Result |
| --- | --- |
| [20 hand-written editing cases](edit_cases.jsonl) | 8 exact matches at [the previous commit](https://github.com/vishalraghav0290/MakeItHuman/commit/f6f4e316a05f03dd75a42d8b859caa31e3224d96), 20 in this version |
| Unit and integration tests | 31 passed, including actual edits that survive reopening Word and PDF files |
| [Installed application](smoke.json) | 36 commands passed across 12 new samples. Three samples changed |
| [Six full PDFs](papers.json) | 1,261 blocks, 25 suggested blocks, zero automatic edits, 65 pages pixel-identical at default rendering resolution |
| [Independent SciHRA replay](scientific.json) | 18 of 300 human and 33 of 300 generated abstracts edited. One human and 299 generated originals flagged, same counts after editing |

The 20 examples exercise the new rules and protected spans. They measure regression coverage, not general editing quality. No measured number, citation or double-quoted span changed in any eligible pair in [the model comparison](results.json). These pattern checks can miss meaning changes. Read the output before using it.

### Full-paper inputs

The links below open the papers in the ACL Anthology. Each PDF was verified by SHA-256, processed into a temporary output, reopened and compared against the expected text. The pixel check applies to unchanged pages. The absence of automatic edits makes this a preservation test. The PDF integration test separately requires a successful edit.

| Paper | Pages | Blocks with suggestions |
| --- | ---: | ---: |
| [Probabilistic FastText](https://aclanthology.org/P18-1001/) | 11 | 3 |
| [A La Carte Embedding](https://aclanthology.org/P18-1002/) | 11 | 1 |
| [Unsupervised Learning of Distributional Relation Vectors](https://aclanthology.org/P18-1003/) | 11 | 0 |
| [Explicit Retrofitting of Distributional Word Vectors](https://aclanthology.org/P18-1004/) | 12 | 3 |
| [Unsupervised Neural Machine Translation with Weight Sharing](https://aclanthology.org/P18-1005/) | 10 | 13 |
| [Triangular Architecture for Rare Language Translation](https://aclanthology.org/P18-1006/) | 10 | 5 |

## Detector results

Each pair contains one human example and one generated example. The table shows accuracy in percent at a **forced 0.5 cutoff** on original texts. The last two columns count errors by the combined model. The application is more conservative and can abstain.

| Test set | Pairs scored | TF-IDF | MLP | TextCNN | Combined | Human flagged | Generated missed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SciHRA / GPT-4o | 288 | 98.78 | 99.13 | 98.09 | 99.31 | 3 | 1 |
| M4 arXiv / ChatGPT | 300 | 99.33 | 99.83 | 99.17 | 99.83 | 0 | 1 |
| M4 arXiv / Davinci | 300 | 51.33 | 54.67 | 56.50 | 54.67 | 0 | 272 |
| M4 arXiv / Cohere | 300 | 50.67 | 52.17 | 53.00 | 52.83 | 0 | 283 |
| M4 peer reviews / ChatGPT | 563 | 79.31 | 68.74 | 61.72 | 66.34 | 0 | 379 |
| Pratama / ChatGPT o1 | 72 | 95.14 | 96.53 | 84.72 | 97.22 | 2 | 2 |
| Pratama / Gemini | 72 | 94.44 | 97.22 | 86.11 | 97.92 | 2 | 1 |
| ACL topics / six earlier samples | 6 | 50.00 | 50.00 | 50.00 | 50.00 | 0 | 6 |
| ACL topics / 12 fresh samples | 12 | 50.00 | 50.00 | 50.00 | 50.00 | 0 | 12 |

The first two rows give 1,171 correct decisions out of 1,176. Under the actual strong-match rule, 582 of 588 generated texts and 2 of 588 human controls received a strong match. Sixteen texts were inconclusive and seven were long. All 12 new generated examples received a weak match. The separate HC3 RoBERTa comparison missed 11 of those 12 and all six earlier examples. **A low score cannot verify human authorship.**

The peer reviews illustrate why a high ranking metric can mislead. The combined ROC AUC was 0.987, yet the 0.5 cutoff missed 379 generated reviews. The raw scores do not transfer reliably between writing domains. For the AI-assisted variants, 30 of 72 ChatGPT revisions and 28 of 72 Gemini revisions received a strong match. Mixed authorship has no binary accuracy here.

### Second training run

After seeing the first model struggle on Davinci, we retrained with alternating ChatGPT and Davinci examples from the training papers. Evaluation paper IDs remained unchanged. The Davinci comparison rose from 54.67% to 92.00%. On the same 72 external human controls, false alarms rose from 2 to 15 at 0.5, and strong matches rose from zero to eight. The package keeps the first model to limit these errors.

These comparisons informed the model choice, so treat them as development results. Cohere was added as a further check after the second training recipe was set. Both versions struggled with it. No threshold was fitted to these test results.

[Bundled model results](results.json) · [Alternative results](mixed.json) · [Training history](training.json) · [Alternative history](mixed_training.json)

## Data and training

[Source manifest and checksums](sources.json) · [Split code](corpora.py) · [Training](train.py) · [Inference](../../src/neural.py)

- [SciHRA-Detect](https://huggingface.co/datasets/mithu-ngl/SciHRA-Detect) supplies the human and GPT-4o pairs. The original scientific benchmark fixes the first 300 test IDs by seeded hash.
- [M4](https://github.com/mbzuai-nlp/M4) supplies arXiv abstracts and PeerRead reviews. There is one review pair per submission. Generator comparisons reuse the same 300 arXiv human controls.
- [Pratama's supplementary materials](https://github.com/ahmadrpratama/ai-text-detection-bias) supply 72 human abstracts with generated and assisted variants. Each comparison reuses those controls.
- [ACL 2018](https://aclanthology.org/volumes/P18-1/) supplies historical abstracts P18-1001 through P18-1018. The [six earlier](../independent/generated.txt) and [12 new](new_samples.txt) AI examples are fictional research descriptions paired by topic in that order. They were written before scoring. Their claims and numbers are invented test data.

Do not sum the table rows as distinct publications. Each split groups variants by paper. The scripts reject normalized text overlap between training, validation and the test collections. Similar topics, near-duplicates and generator-specific formatting can remain. The 4,797 training pairs contain 9,594 texts. The 600 validation pairs are separate from the 600 primary test pairs. The comparator drops an entire pair if either side cannot be scored before or after editing. This excluded 12 SciHRA pairs and 23 review pairs. The older independent SciHRA benchmark scores all 300 test pairs.

The MLP uses 2,048 training-selected unigram and bigram TF-IDF features, then 48 and 16 hidden units. The TextCNN learns 24-dimensional embeddings, two width-three convolution layers with 32 channels, and mean and max pooling. Both use AdamW, dropout and the checkpoint with lowest validation loss. The comparison baseline uses logistic regression on up to 40,000 TF-IDF features. HC3 is an independent pretrained model evaluated only on the ACL pairs.

Training and validation use the first 384 tokens. A logistic regression on validation data maps the mean of the two logits to a comparison score. We export plain NumPy arrays and verify the portable implementation against both PyTorch models on all 1,200 validation texts. Maximum absolute differences were below 0.005 logit units. The packaged archive has SHA-256 `7287d23588871db65235dafcaeff7198354957bcd672bd68025f5705528a426c`.

The app requires 50 alphabetic tokens with at least a quarter in the model vocabulary. This coarse check can miss non-English inputs. A strong match requires both scores at least 0.5 and a combined score above or equal to the larger of 0.9 and the human validation 99th percentile. A weak match requires both below 0.5 and a combined score at most 0.1. Other short inputs are inconclusive. Longer passages use token-weighted logits across balanced windows and show an experimental assessment. Scores are unsuitable for allegations or grading.

## Reproduce the checks

Run from the repository root. The application needs no model download. Research replay downloads public texts to a scratch directory and requires the benchmark dependencies. For the optional HC3 columns, follow the [model download instructions](../../README.md#optional-roberta-comparison) first. Omit both `--hc3` arguments to skip that comparison.

```sh
python -m pip install -e '.[benchmark,model]'
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
D="$(mktemp -d)"
python -m benchmarks.neural.corpora "$D"
python -m unittest discover -s tests
python -m benchmarks.neural.edits
python -m benchmarks.neural.smoke --hc3 hc3-model
python -m benchmarks.neural.papers "$D"
python -m benchmarks.neural.evaluate "$D" --hc3 hc3-model
python -m benchmarks.scientific.run "$D/scihra_detect.csv"
```

To retrain and evaluate both versions without replacing the packaged weights, use the same shell and data directory.

```sh
python -m benchmarks.neural.train "$D" --output "$D/first.npz"
python -m benchmarks.neural.evaluate "$D" --weights "$D/first.npz" --hc3 hc3-model
python -m benchmarks.neural.train "$D" --mixed --output "$D/mixed.npz"
python -m benchmarks.neural.evaluate "$D" --mixed --weights "$D/mixed.npz" --hc3 hc3-model
```

The recorded CPU run used Python 3.12.16, NumPy 2.3.5, PyTorch 2.8.0, scikit-learn 1.8.0, PyMuPDF 1.26.6, ONNX Runtime 1.23.2 and tokenizers 0.22.1. Seed 290 was fixed. Other library versions and hardware may give slightly different scores.

## Research behind the checks

- [M4, EACL 2024](https://aclanthology.org/2024.eacl-long.83/) motivates holding out generators and changing domains.
- [RAID, ACL 2024](https://aclanthology.org/2024.acl-long.674/) motivates separate robustness checks. This experiment does not run the RAID dataset.
- [Ghostbuster, NAACL 2024](https://aclanthology.org/2024.naacl-long.95/) provides a reference for comparisons across domains and writing sources. We did not reproduce its detector.
- [Pratama's accuracy and bias study](https://github.com/ahmadrpratama/ai-text-detection-bias) motivates tracking false alarms on human and AI-assisted writing separately.
