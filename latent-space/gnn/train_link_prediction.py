"""
Link prediction on the latent-space knowledge graph.
GCN encoder (in_channels → 32 → 16) + inner product decoder (GAE).
"""

import sys
import os
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from torch_geometric.nn import GCNConv
from torch_geometric.transforms import RandomLinkSplit, ToUndirected
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
)

sys.path.insert(0, ".")
from load_graph import load_graph  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(SCRIPT_DIR, "..", "dist")

# ── 1. Load & make undirected ──────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument('--no-text', action='store_true')
args = parser.parse_args()
data = load_graph(DIST_DIR, text_features=not args.no_text)
print(f"Loaded graph: {data.num_nodes} nodes, {data.num_edges} edges (directed)")

to_undirected = ToUndirected()
data = to_undirected(data)
print(f"After ToUndirected: {data.num_edges} edges")

# ── 2. Edge split (80 / 10 / 10) ──────────────────────────────────────────────
splitter = RandomLinkSplit(
    num_val=0.1,
    num_test=0.1,
    is_undirected=True,
    add_negative_train_samples=True,
    neg_sampling_ratio=1.0,
)
train_data, val_data, test_data = splitter(data)

pos_train = int(train_data.edge_label.sum().item())
print(f"\nEdge split — train pos: {pos_train}, val: {val_data.edge_label_index.shape[1]}, "
      f"test: {test_data.edge_label_index.shape[1]}")


# ── 3. Model: GCN encoder + inner-product decoder ─────────────────────────────
class GCNEncoder(torch.nn.Module):
    def __init__(self, in_channels: int, hidden: int, out: int) -> None:
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, out)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


def decode(z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Inner product decoder — returns raw logits."""
    return (z[edge_index[0]] * z[edge_index[1]]).sum(dim=-1)


model = GCNEncoder(in_channels=data.x.shape[1], hidden=32, out=16)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


# ── 4. Train / eval helpers ────────────────────────────────────────────────────
def train_step(split_data: object) -> float:
    model.train()
    optimizer.zero_grad()
    z = model(split_data.x, split_data.edge_index)
    logits = decode(z, split_data.edge_label_index)
    loss = F.binary_cross_entropy_with_logits(logits, split_data.edge_label.float())
    loss.backward()
    optimizer.step()
    return float(loss)


@torch.no_grad()
def evaluate(split_data: object) -> tuple[float, float]:
    model.eval()
    z = model(split_data.x, split_data.edge_index)
    probs = torch.sigmoid(decode(z, split_data.edge_label_index)).numpy()
    labels = split_data.edge_label.numpy()
    return roc_auc_score(labels, probs), average_precision_score(labels, probs)


# ── 5. Training loop (200 epochs) ─────────────────────────────────────────────
print("\nTraining for 200 epochs …")
for epoch in range(1, 201):
    loss = train_step(train_data)
    if epoch % 50 == 0:
        val_auc, val_ap = evaluate(val_data)
        print(f"  epoch {epoch:3d} | loss {loss:.4f} | val AUC {val_auc:.4f} | val AP {val_ap:.4f}")


# ── 6. Test set evaluation ─────────────────────────────────────────────────────
print("\n── Test Set ──────────────────────────────────────────────")
model.eval()
with torch.no_grad():
    z_test = model(test_data.x, test_data.edge_index)
    probs_test = torch.sigmoid(decode(z_test, test_data.edge_label_index)).numpy()

labels_test = test_data.edge_label.numpy().astype(int)
preds_bin = (probs_test >= 0.5).astype(int)

auc = roc_auc_score(labels_test, probs_test)
ap = average_precision_score(labels_test, probs_test)
prec, rec, f1, _ = precision_recall_fscore_support(
    labels_test, preds_bin, average="binary", zero_division=0
)

print(f"  AUC:       {auc:.4f}")
print(f"  AP:        {ap:.4f}")
print(f"  Precision: {prec:.4f}")
print(f"  Recall:    {rec:.4f}")
print(f"  F1:        {f1:.4f}")


# ── 7. Predict missing edges ───────────────────────────────────────────────────
print("\n── Top 20 Predicted Missing Edges ───────────────────────")
node_ids = data.node_ids
n = data.num_nodes

# Build existing-edge set (undirected — store as (min, max) pairs)
ei = data.edge_index.numpy()
existing = {(int(min(ei[0, i], ei[1, i])), int(max(ei[0, i], ei[1, i])))
            for i in range(ei.shape[1])}

# Score every non-existing pair
candidates = [
    (u, v)
    for u in range(n)
    for v in range(u + 1, n)
    if (u, v) not in existing
]

cand_t = torch.tensor(candidates, dtype=torch.long).t()
model.eval()
with torch.no_grad():
    z_full = model(data.x, data.edge_index)
    scores_all = torch.sigmoid(decode(z_full, cand_t)).numpy()

ranked = sorted(zip(candidates, scores_all), key=lambda x: x[1], reverse=True)

# Rough conceptual notes — domain adjacency heuristic
_domain_hints: dict[frozenset, str] = {
    frozenset({"transformers", "diffusion"}): "both generative; share attention internals",
    frozenset({"rlhf", "agents"}): "RLHF trains agent policy directly",
    frozenset({"embeddings", "attention"}): "attention computes contextual embeddings",
    frozenset({"batch-processing", "training-loop"}): "batching is core to training",
    frozenset({"cnn", "vision-models"}): "CNNs are canonical vision models",
    frozenset({"gan", "diffusion"}): "both generative image models",
    frozenset({"mel-spectrogram", "audio-features"}): "mel-spec is a type of audio feature",
    frozenset({"fine-tuning", "transfer-learning"}): "fine-tuning is transfer learning",
    frozenset({"vae", "latent-space"}): "VAE defines the latent space",
}


def hint(a: str, b: str) -> str:
    return _domain_hints.get(frozenset({a, b}), "")


top20: list[dict] = []
print()
for rank, ((u, v), score) in enumerate(ranked[:20], 1):
    src, tgt = node_ids[u], node_ids[v]
    note = hint(src, tgt)
    suffix = f"  ← {note}" if note else ""
    print(f"  {rank:2d}. {src} → {tgt} (score: {score:.4f}){suffix}")
    top20.append({"source": src, "target": tgt, "score": round(float(score), 4)})

# Save
out_path = "predicted_edges.json"
with open(out_path, "w") as fh:
    json.dump(top20, fh, indent=2)
print(f"\nSaved {len(top20)} predictions → {out_path}")
