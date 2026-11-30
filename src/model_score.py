"""Local inference for the pinned HC3 RoBERTa ONNX export."""

from pathlib import Path


def score_hc3(text: str, model_dir: Path):
    """Return the token-weighted ChatGPT class score and number of windows."""
    if not text.strip():
        return None, 0
    try:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ValueError("Install model support with pip install -e '.[model]'.") from exc

    model = model_dir / "onnx" / "model_quantized.onnx"
    vocab = model_dir / "tokenizer.json"
    if not model.is_file() or not vocab.is_file():
        raise ValueError("Expected tokenizer.json and onnx/model_quantized.onnx in the model directory.")
    tokenizer = Tokenizer.from_file(str(vocab))
    tokenizer.enable_truncation(max_length=512, stride=0)
    tokenizer.no_padding()
    encoded = tokenizer.encode(text)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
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
