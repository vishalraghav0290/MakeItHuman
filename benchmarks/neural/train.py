"""Fit two independent architectures. Export portable weights for the CLI."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from benchmarks.neural.corpora import SEED, datasets
from src.neural import AbstractScorer, WINDOW, features, vector, encode, tokenize


class TextCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 24, padding_idx=0)
        self.layers = nn.ModuleList([nn.Conv1d(24, 32, 3, padding=1),
                                     nn.Conv1d(32, 32, 3, padding=1)])
        self.dropout = nn.Dropout(0.18)
        self.output = nn.Linear(64, 1)

    def forward(self, ids):
        mask = ids.ne(0).unsqueeze(1)
        x = self.dropout(self.embedding(ids)).transpose(1, 2)
        for layer in self.layers:
            x = torch.relu(layer(x)) * mask
        pooled = torch.cat([x.sum(2) / mask.sum(2), x.amax(2)], dim=1)
        return self.output(self.dropout(pooled))


def fit(model, x, y, split, epochs, lr):
    batches = DataLoader(TensorDataset(x[:split], y[:split]), batch_size=96, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    loss = nn.BCEWithLogitsLoss()
    best = float("inf")
    history = []
    for _ in range(epochs):
        model.train()
        for batch, labels in batches:
            optimizer.zero_grad()
            loss(model(batch), labels).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            scores = torch.cat([model(b) for b in x[split:].split(128)])
            value = loss(scores, y[split:]).item()
            history.append(round(value, 6))
            if value < best:
                best, state, predictions = value, deepcopy(model.state_dict()), scores.numpy()
    model.load_state_dict(state)
    print(type(model).__name__, "validation loss", history, flush=True)
    return predictions[:, 0], history


def train(folder, output, mixed=False):
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    train_pairs, validation, _ = datasets(folder, mixed)
    split = 2 * len(train_pairs)
    rows = [tokenize(t)[:WINDOW] for pair in train_pairs + validation for t in pair]
    y = torch.tensor([0., 1.] * (len(rows) // 2)).reshape(-1, 1)
    # Feature selection, IDF and token frequencies use only the training partition.
    counter = CountVectorizer(analyzer=features, binary=True, min_df=6)
    matrix = counter.fit_transform(rows[:split])
    rank = np.argsort(-chi2(matrix, y[:split, 0].numpy())[0], kind="stable")[:2048]
    terms = counter.get_feature_names_out()[rank].tolist()
    lookup = {term: i for i, term in enumerate(terms)}
    idf = (np.log((1 + split) / (1 + np.asarray(matrix.sum(axis=0)).ravel()[rank])) + 1).astype("f")
    inputs = torch.from_numpy(np.stack([vector(row, lookup, idf) for row in rows]))
    dense = nn.Sequential(nn.Dropout(0.25), nn.Linear(len(terms), 48), nn.ReLU(),
                          nn.Dropout(0.3), nn.Linear(48, 16), nn.ReLU(), nn.Linear(16, 1))
    a, mlp_loss = fit(dense, inputs, y, split, 9, 0.003)
    words = [w for w, _ in Counter(w for row in rows[:split] for w in row).most_common(4096)]
    vocab = {w: i for i, w in enumerate(words, 2)}
    ids = torch.zeros((len(rows), WINDOW), dtype=torch.long)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = torch.tensor(encode(row, vocab))
    conv = TextCNN(len(words) + 2)
    b, cnn_loss = fit(conv, ids, y, split, 12, 0.004)
    # Calibrate the equally weighted logits and set a conservative review threshold.
    valid = ((a + b) / 2).reshape(-1, 1)
    mapping = LogisticRegression(C=1, random_state=SEED).fit(valid, y[split:, 0].numpy())
    human = mapping.predict_proba(valid[::2])[:, 1]
    high = max(0.90, float(np.quantile(human, 0.99, method="higher")))
    data = dict(terms=terms, words=words, idf=idf,
                calibration=[mapping.coef_[0, 0], mapping.intercept_[0], high])
    for i, layer in enumerate([dense[1], dense[4], dense[6]]):
        data[f"w{i}"] = layer.weight.detach().T.numpy().astype("f2")
        data[f"b{i}"] = layer.bias.detach().numpy()
    data["embedding"] = conv.embedding.weight.detach().numpy().astype("f2")
    for i, layer in enumerate(conv.layers):
        kernel = layer.weight.detach().permute(2, 1, 0)
        data[f"k{i}"] = kernel.reshape(-1, kernel.shape[2]).numpy().astype("f2")
        data[f"c{i}"] = layer.bias.detach().numpy()
    data["out"] = conv.output.weight.detach().T.numpy()
    data["bias"] = conv.output.bias.detach().numpy()
    np.savez_compressed(output, **data)
    portable = AbstractScorer(output)
    comparison = np.array([portable.logits(t) for t in rows[split:]])
    errors = np.abs(comparison - np.column_stack([a, b]))
    np.testing.assert_allclose(comparison, np.column_stack([a, b]), atol=0.05, rtol=0.005)
    print(json.dumps({"train_pairs": split//2, "validation_pairs": len(validation),
                      "max_export_logit_error": errors.max(axis=0).tolist(),
                      "mlp_loss": mlp_loss, "cnn_loss": cnn_loss, "cutoff": high}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Destination .npz file")
    parser.add_argument("--mixed", action="store_true", help="Train with alternating ChatGPT and Davinci examples.")
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    train(args.folder, args.output, args.mixed)
