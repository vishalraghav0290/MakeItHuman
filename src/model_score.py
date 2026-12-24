"""Local inference for the pinned HC3 RoBERTa ONNX export."""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _load(model, vocab, model_stamp, vocab_stamp):
    # Cache the model, never the document or its score. File metadata invalidates
    # the cache when a different export is placed at the same location.
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(vocab))
    tokenizer.enable_truncation(max_length=512, stride=0)
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def _stamp(path):
    info = path.stat()
    return info.st_ino, info.st_mtime_ns, info.st_size


def score_hc3(text: str, model_dir: Path):
    """Return the token-weighted ChatGPT class score and number of windows."""
    if not text.strip():
        return None, 0
    model = (model_dir / "onnx" / "model_quantized.onnx").resolve()
    vocab = (model_dir / "tokenizer.json").resolve()
    if not model.is_file() or not vocab.is_file():
        raise ValueError("Expected tokenizer.json and onnx/model_quantized.onnx in the model directory.")
    try:
        import numpy as np
        tokenizer, session = _load(model, vocab, _stamp(model), _stamp(vocab))
    except ImportError as exc:
        raise ValueError("Install model support with pip install -e '.[model]'.") from exc
    encoded = tokenizer.encode(text)
    total = weighted = 0
    windows = [encoded, *encoded.overflowing]
    for window in windows:
        inputs = {"input_ids": np.array([window.ids], dtype=np.int64),
                  "attention_mask": np.array([window.attention_mask], dtype=np.int64)}
        logits = session.run(["logits"], inputs)[0][0]
        weights = np.exp(logits - logits.max())
        count = window.special_tokens_mask.count(0)
        weighted += count * float(weights[1] / weights.sum())
        total += count
    return (weighted / total if total else None), len(windows)
