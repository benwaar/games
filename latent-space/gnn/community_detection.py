"""Community detection on the latent-space knowledge graph.

Methods:
  1. Spectral clustering on the adjacency matrix (k=4, k=6)
  2. K-means on GCN embeddings (k=4, k=6)

Compares each against manual domain tags via Adjusted Rand Index.
Saves a 2x2 comparison plot to gnn/communities.png.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd
import torch
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering, KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from torch_geometric.utils import to_networkx

from load_graph import load_graph

# ── constants ────────────────────────────────────────────────────────────────
DOMAIN_NAMES = ["foundations", "games", "music", "deployment"]
TAG_COLS = ["tag_foundations", "tag_games", "tag_music", "tag_deployment"]
DOMAIN_COLORS = ["#4c9be8", "#e87b4c", "#4ce8a0", "#e84ca0"]
GNN_DIR = os.path.dirname(__file__)
DIST_DIR = os.path.join(GNN_DIR, "..", "dist")


# ── load data ─────────────────────────────────────────────────────────────────
def load_all():
    data = load_graph(DIST_DIR)
    nodes = pd.read_csv(os.path.join(DIST_DIR, "nodes.csv"))

    # Ground truth: argmax over domain tag columns (primary domain)
    tag_matrix = nodes[TAG_COLS].values
    ground_truth = np.argmax(tag_matrix, axis=1)

    # NetworkX undirected graph (for spectral clustering)
    g = to_networkx(data, to_undirected=True)
    g.remove_edges_from(nx.selfloop_edges(g))

    # Adjacency matrix
    adj = nx.to_numpy_array(g, nodelist=range(data.num_nodes))

    # GCN embeddings
    emb = torch.load(
        os.path.join(GNN_DIR, "embeddings.pt"), weights_only=True
    ).numpy()

    node_ids = data.node_ids

    return adj, emb, ground_truth, node_ids, nodes


# ── t-SNE on embeddings ───────────────────────────────────────────────────────
def compute_tsne(emb: np.ndarray) -> np.ndarray:
    tsne = TSNE(n_components=2, random_state=42, perplexity=10, max_iter=1000)
    return tsne.fit_transform(emb)


# ── clustering ────────────────────────────────────────────────────────────────
def run_spectral(adj: np.ndarray, k: int) -> np.ndarray:
    sc = SpectralClustering(
        n_clusters=k,
        affinity="precomputed",
        random_state=42,
        assign_labels="kmeans",
    )
    return sc.fit_predict(adj)


def run_kmeans(emb: np.ndarray, k: int) -> np.ndarray:
    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    return km.fit_predict(emb)


# ── print cluster summary ─────────────────────────────────────────────────────
def print_cluster_summary(
    labels: np.ndarray,
    ground_truth: np.ndarray,
    node_ids: list,
    method_name: str,
    k: int,
):
    ari = adjusted_rand_score(ground_truth, labels)
    print(f"\n{'=' * 60}")
    print(f"  {method_name}  k={k}   ARI={ari:.3f}")
    print(f"{'=' * 60}")

    for c in range(k):
        mask = labels == c
        members = [node_ids[i] for i in range(len(node_ids)) if mask[i]]

        # Dominant domain
        domain_counts = np.bincount(ground_truth[mask], minlength=4)
        dominant_domain = DOMAIN_NAMES[np.argmax(domain_counts)]
        counts_str = " | ".join(
            f"{DOMAIN_NAMES[d]}:{domain_counts[d]}"
            for d in range(4)
            if domain_counts[d] > 0
        )

        print(f"\n  Cluster {c} [{dominant_domain}] ({counts_str}):")
        print(f"    {', '.join(members)}")

    return ari


# ── plot ───────────────────────────────────────────────────────────────────────
def plot_communities(
    xy: np.ndarray,
    clusterings: list,  # list of (labels, title, ari)
    save_path: str,
):
    bg = "#0d1117"
    fg = "#e6edf3"
    # 8 distinguishable colours that work on dark bg
    palette = [
        "#4c9be8", "#e87b4c", "#4ce8a0", "#e84ca0",
        "#b04ce8", "#e8d44c", "#4ce8e8", "#e84c4c",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.patch.set_facecolor(bg)
    fig.suptitle("Community Detection — Latent Space Knowledge Graph", color=fg, fontsize=14, y=1.01)

    for ax, (labels, title, ari) in zip(axes.flat, clusterings):
        ax.set_facecolor(bg)
        k = len(np.unique(labels))
        for c in range(k):
            mask = labels == c
            ax.scatter(
                xy[mask, 0], xy[mask, 1],
                c=palette[c % len(palette)],
                s=55, alpha=0.88, edgecolors="none",
                label=f"C{c}",
            )
        ax.set_title(f"{title}\nARI={ari:.3f}", color=fg, fontsize=10, pad=6)
        ax.tick_params(colors=fg, labelsize=7)
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.legend(
            fontsize=7, framealpha=0.3, labelcolor=fg,
            facecolor="#161b22", edgecolor="#30363d",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=bg)
    print(f"\nSaved: {save_path}")


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    print("Loading graph and embeddings …")
    adj, emb, ground_truth, node_ids, nodes = load_all()
    print(f"  {len(node_ids)} nodes | embeddings shape: {emb.shape}")

    print("\nComputing t-SNE on GCN embeddings …")
    xy = compute_tsne(emb)

    # Run all four clusterings
    spec4 = run_spectral(adj, k=4)
    spec6 = run_spectral(adj, k=6)
    km4   = run_kmeans(emb, k=4)
    km6   = run_kmeans(emb, k=6)

    ari_spec4 = print_cluster_summary(spec4, ground_truth, node_ids, "Spectral", 4)
    ari_spec6 = print_cluster_summary(spec6, ground_truth, node_ids, "Spectral", 6)
    ari_km4   = print_cluster_summary(km4,   ground_truth, node_ids, "K-Means (embeddings)", 4)
    ari_km6   = print_cluster_summary(km6,   ground_truth, node_ids, "K-Means (embeddings)", 6)

    # Save plot
    save_path = os.path.join(GNN_DIR, "communities.png")
    plot_communities(
        xy,
        [
            (spec4, "Spectral  k=4", ari_spec4),
            (spec6, "Spectral  k=6", ari_spec6),
            (km4,   "K-Means emb  k=4", ari_km4),
            (km6,   "K-Means emb  k=6", ari_km6),
        ],
        save_path,
    )

    # Summary
    best = max(
        [("Spectral k=4", ari_spec4), ("Spectral k=6", ari_spec6),
         ("K-Means emb k=4", ari_km4), ("K-Means emb k=6", ari_km6)],
        key=lambda x: x[1],
    )
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"  Spectral k=4         ARI={ari_spec4:.3f}")
    print(f"  Spectral k=6         ARI={ari_spec6:.3f}")
    print(f"  K-Means emb k=4      ARI={ari_km4:.3f}")
    print(f"  K-Means emb k=6      ARI={ari_km6:.3f}")
    print(f"\n  Best: {best[0]}  (ARI={best[1]:.3f})")
    print()

    note = (
        "Note: ARI is capped by the class imbalance — 'foundations' "
        "holds 81% of nodes, so any method that isolates the minority "
        "domains (games/music/deployment) scores well."
    )
    print(f"  {note}")
    print()


if __name__ == "__main__":
    main()
