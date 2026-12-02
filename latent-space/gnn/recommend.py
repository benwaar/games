"""Study path recommender using trained GCN embeddings.

Usage:
    python3 -I recommend.py <concept-id> [<concept-id> ...]

Example:
    python3 -I recommend.py attention transformers embeddings
"""

import sys
import argparse
import json
import pandas as pd
import torch
import torch.nn.functional as F
from pathlib import Path

# --- paths -------------------------------------------------------------------

GNN_DIR = Path(__file__).parent
DIST_DIR = GNN_DIR.parent / "dist"
EMBEDDINGS_PATH = GNN_DIR / "embeddings.pt"


# --- data loading ------------------------------------------------------------

def load_data():
    nodes = pd.read_csv(DIST_DIR / "nodes.csv")
    edges = pd.read_csv(DIST_DIR / "edges.csv", comment="#")

    with open(DIST_DIR / "node_map.json") as f:
        node_map = json.load(f)  # {str(idx): id}

    # Reverse map: id -> idx
    id_to_idx = {v: int(k) for k, v in node_map.items()}

    embeddings = torch.load(EMBEDDINGS_PATH, weights_only=True)  # [52, 16]

    return nodes, edges, id_to_idx, embeddings


# --- strategy 1: embedding nearest neighbour ---------------------------------

def embedding_recommendations(
    completed_ids: list[str],
    nodes: pd.DataFrame,
    id_to_idx: dict,
    embeddings: torch.Tensor,
    k: int = 5,
) -> list[tuple[str, float]]:
    """Return top-K uncompleted concepts by cosine similarity to the centroid."""
    completed_idxs = [id_to_idx[cid] for cid in completed_ids if cid in id_to_idx]
    if not completed_idxs:
        return []

    centroid = embeddings[completed_idxs].mean(dim=0, keepdim=True)  # [1, 16]
    centroid_norm = F.normalize(centroid, dim=1)
    emb_norm = F.normalize(embeddings, dim=1)                        # [N, 16]
    sims = (emb_norm @ centroid_norm.T).squeeze(1)                   # [N]

    all_node_ids = nodes["id"].tolist()
    completed_set = set(completed_ids)

    ranked: list[tuple[str, float]] = []
    for idx in sims.argsort(descending=True).tolist():
        node_id = all_node_ids[idx]
        if node_id not in completed_set:
            ranked.append((node_id, round(sims[idx].item(), 4)))
        if len(ranked) >= k:
            break

    return ranked


# --- strategy 2: prerequisite unlock ----------------------------------------

def prerequisite_recommendations(
    completed_ids: list[str],
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    id_to_idx: dict,
) -> list[tuple[str, list[str]]]:
    """Return concepts whose ALL 'requires' prerequisites are in completed_ids."""
    all_node_ids = nodes["id"].tolist()
    idx_to_id = {v: k for k, v in id_to_idx.items()}
    completed_set = set(completed_ids)

    # Build prereq map: target_id -> list of source_ids (requires edges)
    req_edges = edges[edges["type"] == "requires"]
    prereq_map: dict[str, list[str]] = {}
    for _, row in req_edges.iterrows():
        src_id = all_node_ids[int(row["source_idx"])]
        tgt_id = all_node_ids[int(row["target_idx"])]
        prereq_map.setdefault(tgt_id, []).append(src_id)

    unlocked: list[tuple[str, list[str]]] = []
    for node_id in all_node_ids:
        if node_id in completed_set:
            continue
        prereqs = prereq_map.get(node_id, [])
        if prereqs and all(p in completed_set for p in prereqs):
            unlocked.append((node_id, prereqs))

    return unlocked


# --- output ------------------------------------------------------------------

def print_report(
    completed_ids: list[str],
    emb_recs: list[tuple[str, float]],
    prereq_recs: list[tuple[str, list[str]]],
) -> None:
    print(f"\nCompleted: {', '.join(completed_ids)}\n")

    print("=== Embedding-based recommendations ===")
    if emb_recs:
        for i, (cid, score) in enumerate(emb_recs, 1):
            print(f"  {i}. {cid} (similarity: {score:.2f})")
    else:
        print("  (no recommendations — check concept IDs)")

    print()
    print("=== Prerequisite-unlocked ===")
    if prereq_recs:
        for cid, prereqs in prereq_recs:
            prereq_str = ", ".join(f"{p} ✓" for p in prereqs)
            print(f"  - {cid} (requires: {prereq_str})")
    else:
        print("  (none — no concept has all prerequisites satisfied)")

    print()

    emb_set = {cid for cid, _ in emb_recs}
    prereq_set = {cid for cid, _ in prereq_recs}
    both = sorted(emb_set & prereq_set)
    emb_only = sorted(emb_set - prereq_set)
    prereq_only = sorted(prereq_set - emb_set)

    print("=== Comparison ===")
    if both:
        print(f"  Both recommend: {', '.join(both)}")
    else:
        print("  Both recommend: (none)")
    if emb_only:
        print(f"  Embedding-only: {', '.join(emb_only)}")
    if prereq_only:
        print(f"  Prerequisite-only: {', '.join(prereq_only)}")
    print()


# --- CLI ---------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend what to study next given completed concepts."
    )
    parser.add_argument(
        "concepts",
        nargs="+",
        metavar="CONCEPT_ID",
        help="IDs of completed concepts (e.g. attention transformers embeddings)",
    )
    parser.add_argument(
        "-k",
        type=int,
        default=5,
        help="Number of embedding-based recommendations (default: 5)",
    )
    args = parser.parse_args()

    nodes, edges, id_to_idx, embeddings = load_data()

    all_valid = set(id_to_idx.keys())
    unknown = [cid for cid in args.concepts if cid not in all_valid]
    if unknown:
        print(f"Warning: unknown concept IDs: {', '.join(unknown)}", file=sys.stderr)

    completed = [cid for cid in args.concepts if cid in all_valid]
    if not completed:
        print("No valid concept IDs provided. Available IDs:", file=sys.stderr)
        print("  " + ", ".join(sorted(all_valid)), file=sys.stderr)
        sys.exit(1)

    emb_recs = embedding_recommendations(completed, nodes, id_to_idx, embeddings, k=args.k)
    prereq_recs = prerequisite_recommendations(completed, nodes, edges, id_to_idx)

    print_report(completed, emb_recs, prereq_recs)


if __name__ == "__main__":
    main()
