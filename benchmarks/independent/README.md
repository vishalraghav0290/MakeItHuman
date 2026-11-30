# Topic-paired independent detector check

This replay uses the first six long-paper abstracts from ACL 2018 (P18-1001 through P18-1006) and six new model-written examples on the same research topics. The six generated examples were frozen before the detector was run and before they were shared with anyone editing the engine. They are fictional research descriptions generated for this check. The archived abstracts are read directly from a pinned [ACL Anthology data file](https://github.com/acl-org/acl-anthology/blob/fe5b0c4502ef107a4d7fc0657a37aa580605c5f2/data/xml/P18.xml).

The external model is [HC3 RoBERTa](https://huggingface.co/Hello-SimpleAI/chatgpt-detector-roberta), trained on human and ChatGPT answers. We used its pinned quantized ONNX export, one CPU, two intra-op threads, ONNX Runtime 1.23.2 and tokenizers 0.22.1. Each passage fit in one model window. The CSV columns give the softmax value for the ChatGPT class in the range 0 to 1. At the binary decision threshold of 0.5, the model assigned all 12 original passages and both sets of 12 rewritten outputs to the human class. It classified all six historical examples correctly and missed all six generated examples before editing. Any change in a sub-threshold score should be read in that context.

| Fixed test result | Original engine | Revised engine |
| --- | ---: | ---: |
| Passages edited out of 12 | 12 | 2 |
| Historical passages called ChatGPT after editing | 0 / 6 | 0 / 6 |
| Generated passages called ChatGPT after editing | 0 / 6 | 0 / 6 |

The old engine's local score and the revised engine's phrase-coverage score have different definitions. Their numerical changes across versions do not measure changes in authorship accuracy. This small set covers one subject area, one generated writing source, and one independent model. Turnitin results and the results of other services require separate observations. The per-sample scores are in [baseline.csv](baseline.csv) and [revised.csv](revised.csv).

## Reproduce the measurements

From the repository root, install the optional model support and download the pinned public inputs to a scratch directory. The published abstracts are excluded from the repository.

```sh
python -m pip install -e '.[model]'
mkdir -p /tmp/mih-check
cd /tmp/mih-check
curl -fL -o P18.xml https://raw.githubusercontent.com/acl-org/acl-anthology/fe5b0c4502ef107a4d7fc0657a37aa580605c5f2/data/xml/P18.xml
hf download onnx-community/chatgpt-detector-roberta-ONNX tokenizer.json onnx/model_quantized.onnx --revision 5e322d03f252be8c091b9d39189cd22269c95192 --local-dir hc3
cd -
python benchmarks/independent/replay.py cases /tmp/mih-check/P18.xml > /tmp/mih-check/revised.jsonl
python benchmarks/independent/replay.py compare /tmp/mih-check/revised.jsonl /tmp/mih-check/hc3 > /tmp/mih-check/revised.csv
```

For the old engine, use a worktree so the same benchmark code scores both versions. Run this setup once.

```sh
git worktree add --detach /tmp/mih-check/baseline fb77661bb78ed975b62ee0801512a1cbef112730
python benchmarks/independent/replay.py cases /tmp/mih-check/P18.xml --engine /tmp/mih-check/baseline > /tmp/mih-check/baseline.jsonl
python benchmarks/independent/replay.py compare /tmp/mih-check/baseline.jsonl /tmp/mih-check/hc3 > /tmp/mih-check/baseline.csv
```

The replay verifies the archive, tokenizer, and model weight fingerprints before inference. Both JSONL files can also be supplied to `python -m src.evaluation` to compare the drafts or attach actual external reports.
