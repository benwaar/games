"""Load exported CSVs into a PyTorch Geometric Data object."""

import json
import os
import sys
import pandas as pd
import torch
from torch_geometric.data import Data


def load_graph(dist_dir: str = "../dist", text_features: bool = True) -> Data:
    nodes = pd.read_csv(f"{dist_dir}/nodes.csv")
    edges = pd.read_csv(f"{dist_dir}/edges.csv", comment="#")

    with open(f"{dist_dir}/node_map.json") as f:
        node_map = json.load(f)

    # Edge index: PyG expects [2, num_edges] LongTensor
    edge_index = torch.tensor(
        [edges["source_idx"].values, edges["target_idx"].values],
        dtype=torch.long,
    )

    # Node features: numeric columns only
    feature_cols = [
        "type", "status", "degree_in", "degree_out", "date_year",
        "tag_foundations", "tag_games", "tag_music", "tag_deployment",
    ]
    x = torch.tensor(nodes[feature_cols].values, dtype=torch.float)

    if text_features:
        text_path = os.path.join(dist_dir, 'text_embeddings.pt')
        if os.path.exists(text_path):
            text_emb = torch.load(text_path, weights_only=True)
            assert text_emb.shape[0] == x.shape[0], f"Text embedding count {text_emb.shape[0]} != node count {x.shape[0]}"
            x = torch.cat([x, text_emb], dim=1)
            print(f"  Loaded text embeddings: {text_emb.shape[1]} dims → total features: {x.shape[1]}")

    # Node IDs for reference
    node_ids = nodes["id"].tolist()

    data = Data(x=x, edge_index=edge_index)
    data.node_ids = node_ids
    data.node_map = node_map

    return data


if __name__ == "__main__":
    use_text = '--no-text' not in sys.argv
    data = load_graph(text_features=use_text)
    print(f"Nodes: {data.num_nodes}")
    print(f"Edges: {data.num_edges}")
    print(f"Node features: {data.x.shape}")
    print(f"Edge index: {data.edge_index.shape}")
    print(f"Directed: {data.is_directed()}")
    print(f"Has self-loops: {data.has_self_loops()}")
    print(f"Feature columns: type, status, degree_in, degree_out, date_year, tag_foundations, tag_games, tag_music, tag_deployment")
    print(f"\nFirst 5 nodes:")
    for i in range(min(5, data.num_nodes)):
        print(f"  {data.node_ids[i]}: {data.x[i].tolist()}")
