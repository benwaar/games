"""Train a 2-layer GCN autoencoder on the latent-space knowledge graph."""

import sys
import os
import argparse

# Resolve dist dir relative to this file
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(SCRIPT_DIR, "..", "dist")
OUT_DIR = SCRIPT_DIR

import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_undirected
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, SCRIPT_DIR)
from load_graph import load_graph


# ── Model ────────────────────────────────────────────────────────────────────

class GCNEncoder(torch.nn.Module):
    def __init__(self, in_channels: int, hidden: int = 32, out: int = 16):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, out)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


def decode(z, edge_index):
    """Inner-product decoder — returns logits for each edge in edge_index."""
    src, dst = edge_index
    return (z[src] * z[dst]).sum(dim=-1)


# ── Training ─────────────────────────────────────────────────────────────────

def build_negative_edges(edge_index: torch.Tensor, num_nodes: int, num_neg: int) -> torch.Tensor:
    """Sample random non-edges for the negative training signal."""
    pos_set = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
    neg_src, neg_dst = [], []
    rng = np.random.default_rng(42)
    while len(neg_src) < num_neg:
        s = int(rng.integers(num_nodes))
        d = int(rng.integers(num_nodes))
        if s != d and (s, d) not in pos_set:
            neg_src.append(s)
            neg_dst.append(d)
    return torch.tensor([neg_src, neg_dst], dtype=torch.long)


def train(epochs: int = 200, print_every: int = 50):
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-text', action='store_true')
    args = parser.parse_args()
    data = load_graph(DIST_DIR, text_features=not args.no_text)

    # Make undirected so GCN message passing flows both ways
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)

    model = GCNEncoder(in_channels=data.x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    num_pos = data.edge_index.shape[1]
    neg_edge_index = build_negative_edges(data.edge_index, data.num_nodes, num_pos)

    # Labels: 1 for real edges, 0 for non-edges
    pos_labels = torch.ones(num_pos)
    neg_labels = torch.zeros(num_pos)

    model.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        z = model(data.x, data.edge_index)

        pos_logits = decode(z, data.edge_index)
        neg_logits = decode(z, neg_edge_index)

        logits = torch.cat([pos_logits, neg_logits])
        labels = torch.cat([pos_labels, neg_labels])
        loss = F.binary_cross_entropy_with_logits(logits, labels)

        loss.backward()
        optimizer.step()

        if epoch % print_every == 0:
            print(f"  epoch {epoch:3d}/{epochs}  loss={loss.item():.4f}")

    model.eval()
    with torch.no_grad():
        embeddings = model(data.x, data.edge_index)

    return embeddings, data


# ── Visualisation ─────────────────────────────────────────────────────────────

DOMAIN_COLOURS = {
    "foundations": "#4a9eff",   # blue
    "games":       "#4caf50",   # green
    "music":       "#ff9800",   # orange
    "deployment":  "#f44336",   # red
    "multi":       "#9e9e9e",   # grey
    "none":        "#9e9e9e",   # grey
}


def node_domain(x_row: torch.Tensor) -> str:
    """Return dominant domain tag from feature vector (indices 5-8)."""
    tags = {
        "foundations": x_row[5].item(),
        "games":       x_row[6].item(),
        "music":       x_row[7].item(),
        "deployment":  x_row[8].item(),
    }
    active = [k for k, v in tags.items() if v > 0]
    if len(active) == 0:
        return "none"
    if len(active) > 1:
        return "multi"
    return active[0]


def plot_tsne(embeddings: torch.Tensor, data, out_path: str):
    emb_np = embeddings.numpy()
    tsne = TSNE(n_components=2, perplexity=min(10, data.num_nodes - 1), random_state=42, max_iter=1000)
    coords = tsne.fit_transform(emb_np)

    domains = [node_domain(data.x[i]) for i in range(data.num_nodes)]
    colours = [DOMAIN_COLOURS[d] for d in domains]

    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    scatter = ax.scatter(
        coords[:, 0], coords[:, 1],
        c=colours, s=80, alpha=0.9, zorder=3,
    )

    for i, node_id in enumerate(data.node_ids):
        ax.annotate(
            node_id,
            (coords[i, 0], coords[i, 1]),
            xytext=(4, 4), textcoords="offset points",
            fontsize=5.5, color="#cccccc", alpha=0.85,
        )

    # Legend
    for domain, colour in DOMAIN_COLOURS.items():
        if domain == "none":
            continue
        ax.scatter([], [], c=colour, label=domain, s=60)
    ax.legend(
        loc="upper left", fontsize=9,
        facecolor="#1a1a2e", edgecolor="#444", labelcolor="white",
    )

    ax.set_title("GCN Node Embeddings — t-SNE (latent-space knowledge graph)", color="white", fontsize=12, pad=12)
    ax.tick_params(colors="#555")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"\nPlot saved to {out_path}")


# ── Cluster analysis ──────────────────────────────────────────────────────────

def analyse_clusters(embeddings: torch.Tensor, data):
    """Print which concepts cluster together and compare against domain tags."""
    emb_np = embeddings.numpy()
    tsne = TSNE(n_components=2, perplexity=min(10, data.num_nodes - 1), random_state=42, max_iter=1000)
    coords = tsne.fit_transform(emb_np)

    # Rough quadrant grouping by t-SNE coordinates
    cx, cy = coords[:, 0].mean(), coords[:, 1].mean()
    quadrant_names = {(True, True): "top-right", (True, False): "bottom-right",
                      (False, True): "top-left", (False, False): "bottom-left"}
    groups: dict[str, list] = {q: [] for q in quadrant_names.values()}

    for i, node_id in enumerate(data.node_ids):
        q = quadrant_names[(coords[i, 0] > cx, coords[i, 1] > cy)]
        domain = node_domain(data.x[i])
        groups[q].append((node_id, domain))

    print("\n--- Cluster analysis (t-SNE quadrants) ---")
    for quad, members in groups.items():
        domains = [d for _, d in members]
        dominant = max(set(domains), key=domains.count) if domains else "—"
        print(f"\n{quad.upper()} ({len(members)} nodes, dominant domain: {dominant})")
        for node_id, domain in sorted(members, key=lambda x: x[1]):
            print(f"  {node_id:35s}  [{domain}]")

    # Domain purity: what fraction of same-domain nodes end up in the same quadrant?
    print("\n--- Domain tag vs learned cluster alignment ---")
    for domain in ["foundations", "games", "music", "deployment"]:
        nodes_in_domain = [(i, data.node_ids[i]) for i in range(data.num_nodes)
                           if node_domain(data.x[i]) == domain]
        if not nodes_in_domain:
            continue
        quad_counts: dict[str, int] = {}
        for i, _ in nodes_in_domain:
            q = quadrant_names[(coords[i, 0] > cx, coords[i, 1] > cy)]
            quad_counts[q] = quad_counts.get(q, 0) + 1
        top_quad = max(quad_counts, key=quad_counts.get)
        purity = quad_counts[top_quad] / len(nodes_in_domain)
        print(f"  {domain:12s}  {len(nodes_in_domain):2d} nodes  "
              f"→ {purity*100:.0f}% in {top_quad}  "
              f"({'strong' if purity >= 0.6 else 'weak'} cluster)")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Training GCN autoencoder on latent-space knowledge graph...")
    print(f"  dist dir: {DIST_DIR}")

    embeddings, data = train(epochs=200, print_every=50)

    emb_path = os.path.join(OUT_DIR, "embeddings.pt")
    torch.save(embeddings, emb_path)
    print(f"\nEmbeddings saved to {emb_path}  shape={tuple(embeddings.shape)}")

    plot_path = os.path.join(OUT_DIR, "embeddings_tsne.png")
    plot_tsne(embeddings, data, plot_path)

    analyse_clusters(embeddings, data)
