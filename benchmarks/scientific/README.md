# Independent scientific abstract benchmark

This experiment asks whether actual MakeItHuman edits change a separate text classifier's decisions on unseen papers. The classifier runs locally and never participates in choosing edits.

## Data and split

Mithusan Naguleswaran's SciHRA-Detect pairs human abstracts from pre-2020 papers with GPT-4o abstracts generated from those papers. The source collection includes arXiv, JSTOR, PubMed and NLPeer. The upstream dataset card lists Apache 2.0. Download the data from the publisher using the pinned command below; this repository includes only code and aggregate results. [Author's documentation](https://github.com/mithuGit/SciHRA-Detect) · [Pinned dataset](https://huggingface.co/datasets/mithu-ngl/SciHRA-Detect/tree/0052f668c39a5e0db867672cfd404550a8c4e4aa)

Take the original human and fully generated abstracts for each paper. Skip paper IDs and normalized exact duplicates already seen, and exclude pairs with missing or identical texts. Order the remaining papers by a salted SHA-256 of the source article ID (seed 290). Reserve the first 300 paper IDs and **both** of their abstracts for evaluation. Fit the vocabulary, document frequencies, and classification weights using only the remaining papers. Author and topic overlap across these sets remains possible.

The independent classifier uses word unigrams and bigrams, TF-IDF with sublinear term frequency and an L2 logistic regression classifier. Flag a text when its classifier output reaches 0.5. The script reports accuracy against known provenance on this balanced dataset, the false-positive count on human controls, the flag count on generated abstracts, the number of edited texts, and paired flag changes. The mean score delta is in percentage points of this classifier's output. Each abstract passes through the default paragraph engine once, retaining its internal candidate-search behavior.

## Reproduce

From the repository root in a Python 3.12 environment:

```sh
python -m pip install -e . 'scikit-learn==1.8.0'
curl -fL --retry 2 'https://huggingface.co/datasets/mithu-ngl/SciHRA-Detect/resolve/0052f668c39a5e0db867672cfd404550a8c4e4aa/scihra_detect.csv' -o /tmp/scihra_detect.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=. python benchmarks/scientific/run.py /tmp/scihra_detect.csv
```

The script verifies the entire CSV's SHA-256. To reproduce the older rewrite engine, create a detached worktree for commit `fb77661bb78ed975b62ee0801512a1cbef112730` and run the same final command with `PYTHONPATH` set to that worktree.

These results apply to this corpus, generator, split and classifier. A full college submission contains sections and other material beyond the abstract. Turnitin uses its own model and document-level metrics.

## Held-out results

Both runs trained on the same 2,700 paper pairs and evaluated the same 300 held-out paper pairs. Each column below counts abstracts out of 300.

| Engine | Human abstracts edited | Human abstracts flagged | GPT-4o abstracts edited | GPT-4o abstracts flagged |
| --- | ---: | ---: | ---: | ---: |
| Before editing | 0 | 1 | 0 | 299 |
| Original engine (fb77661) | 297 | 0 | 300 | 296 |
| Revised engine | 15 | 1 | 31 | 299 |

The original engine moved three generated abstracts below the independent threshold. The revised engine moved none. In the raw abstracts, this classifier correctly classified 598 of 600 (99.67%, ROC AUC 0.99987). The dataset's source and generation procedure make these pairs unusually distinguishable. Across all 3,000 pairs the median whitespace word count was 149 in human abstracts and 214 in generated abstracts. An in-domain test therefore cannot estimate accuracy on other model families or a college's papers. [Full paired counts and score changes](results.json)
