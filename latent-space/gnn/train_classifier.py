"""
Node classification: predict domain tags from structural (+ optional text) features.

Input:  indices 0-4 (type, status, degree_in, degree_out, date_year)
        indices 9+  (text embeddings, 32 dims — when --no-text is NOT set)
Labels: indices 5-8 (tag_foundations, tag_games, tag_music, tag_deployment)
Model:  2-layer GCN → Linear → sigmoid (multi-label, BCEWithLogitsLoss)
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected
from sklearn.metrics import precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(__file__))
from load_graph import load_graph

DOMAIN_NAMES = ["foundations", "games", "music", "deployment"]
LABEL_INDICES = [5, 6, 7, 8]
FEATURE_INDICES = list(range(5))

HIDDEN1 = 32
HIDDEN2 = 16
PRINT_EVERY = 50
TRAIN_RATIO = 0.8
SEED = 42


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-text', action='store_true', help='Use structural features only')
    parser.add_argument('--epochs', type=int, default=500)
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GCNClassifier(torch.nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, HIDDEN1)
        self.conv2 = GCNConv(HIDDEN1, HIDDEN2)
        self.classifier = Linear(HIDDEN2, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        return self.classifier(x)  # raw logits — sigmoid applied at eval


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def train_test_split(num_nodes: int, train_ratio: float, seed: int):
    torch.manual_seed(seed)
    perm = torch.randperm(num_nodes)
    n_train = int(num_nodes * train_ratio)
    return perm[:n_train], perm[n_train:]


def hamming_accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of individual label slots that are correct."""
    correct = (preds == labels).float()
    return correct.mean().item()


def exact_match_accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    """Fraction of nodes where ALL labels match exactly."""
    matches = (preds == labels).all(dim=1).float()
    return matches.mean().item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()

    print("Loading graph…")
    data = load_graph(text_features=not args.no_text)

    # Make undirected
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    print(f"Nodes: {data.num_nodes}  |  Edges (undirected): {data.num_edges}")

    # Labels are always the domain tag columns (indices 5-8 of original 9 structural features)
    y = data.x[:, LABEL_INDICES].float()              # [N, 4]  (0/1 multi-label)

    # Features: structural (0-4) + optional text (9 onwards)
    structural = data.x[:, FEATURE_INDICES]           # [N, 5]
    if data.x.shape[1] > 9 and not args.no_text:
        text_feats = data.x[:, 9:]                    # text embeddings start at column 9
        x = torch.cat([structural, text_feats], dim=1)
        print(f"Features: {structural.shape[1]} structural + {text_feats.shape[1]} text = {x.shape[1]} total")
    else:
        x = structural
        print(f"Features: {x.shape[1]} structural only")

    edge_index = data.edge_index

    num_nodes = data.num_nodes
    num_classes = len(DOMAIN_NAMES)

    # Train/test split
    train_idx, test_idx = train_test_split(num_nodes, TRAIN_RATIO, SEED)
    print(f"Train nodes: {len(train_idx)}  |  Test nodes: {len(test_idx)}")

    # Class balance info
    print("\nLabel distribution (across all nodes):")
    for i, name in enumerate(DOMAIN_NAMES):
        pos = int(y[:, i].sum().item())
        print(f"  {name:14s}: {pos}/{num_nodes} positive ({100*pos/num_nodes:.1f}%)")

    # Compute class weights — sqrt of inverse frequency for gentler rebalancing
    pos_counts = y.sum(dim=0)
    neg_counts = y.shape[0] - pos_counts
    pos_weight = (neg_counts / pos_counts.clamp(min=1)).sqrt().clamp(max=3.0)
    print(f"\nClass weights (pos_weight): {dict(zip(DOMAIN_NAMES, pos_weight.tolist()))}")

    # Model
    model = GCNClassifier(in_channels=x.shape[1], num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Training loop
    print("\nTraining…")
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index)                 # [N, 4]
        loss = criterion(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if epoch % PRINT_EVERY == 0:
            print(f"  Epoch {epoch:3d}  loss={loss.item():.4f}")

    # Evaluation
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).long()

    test_preds  = preds[test_idx].numpy()
    test_labels = y[test_idx].long().numpy()

    print("\n--- Test results ---")
    per_domain = {}
    for i, name in enumerate(DOMAIN_NAMES):
        p, r, f, _ = precision_recall_fscore_support(
            test_labels[:, i], test_preds[:, i],
            average="binary", zero_division=0
        )
        per_domain[name] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
        print(f"  {name:14s}  P={p:.3f}  R={r:.3f}  F1={f:.3f}")

    test_preds_t  = torch.tensor(test_preds)
    test_labels_t = torch.tensor(test_labels)
    hamming = hamming_accuracy(test_preds_t, test_labels_t)
    exact   = exact_match_accuracy(test_preds_t, test_labels_t)
    print(f"\n  Hamming accuracy : {hamming:.4f}")
    print(f"  Exact match      : {exact:.4f}")

    # Easiest / hardest
    f1_scores = {name: v["f1"] for name, v in per_domain.items()}
    ranked = sorted(f1_scores.items(), key=lambda kv: kv[1], reverse=True)
    print(f"\n  Easiest to predict: {ranked[0][0]}  (F1={ranked[0][1]:.3f})")
    print(f"  Hardest to predict: {ranked[-1][0]}  (F1={ranked[-1][1]:.3f})")

    # Confusion examples
    print("\n--- Confusion examples (up to 10) ---")
    confusion_examples = []
    test_node_indices = test_idx.tolist()
    node_ids = data.node_ids
    shown = 0
    for j, node_global_idx in enumerate(test_node_indices):
        pred_row  = test_preds[j]
        label_row = test_labels[j]
        if not (pred_row == label_row).all():
            pred_names  = [DOMAIN_NAMES[k] for k in range(num_classes) if pred_row[k]]
            label_names = [DOMAIN_NAMES[k] for k in range(num_classes) if label_row[k]]
            node_id = node_ids[node_global_idx]
            confusion_examples.append({
                "node": node_id,
                "true_labels": label_names,
                "pred_labels": pred_names,
            })
            if shown < 10:
                print(f"  {node_id}")
                print(f"    true: {label_names or ['none']}")
                print(f"    pred: {pred_names or ['none']}")
                shown += 1

    if not confusion_examples:
        print("  (no misclassifications on test set)")

    # Save results
    results = {
        "num_nodes": num_nodes,
        "num_train": len(train_idx),
        "num_test": len(test_idx),
        "per_domain": per_domain,
        "overall": {
            "hamming_accuracy": round(hamming, 4),
            "exact_match_accuracy": round(exact, 4),
        },
        "ranking": [{"domain": name, "f1": f1} for name, f1 in ranked],
        "final_train_loss": round(losses[-1], 6),
        "confusion_examples": confusion_examples[:20],
    }
    out_path = os.path.join(os.path.dirname(__file__), "classification_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()
