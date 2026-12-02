"""Load exported CSVs into a PyTorch Geometric Data object."""

import json
import pandas as pd
import torch
from torch_geometric.data import Data


def load_graph(dist_dir: str = "../dist") -> Data:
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

    # Node IDs for reference
    node_ids = nodes["id"].tolist()

    data = Data(x=x, edge_index=edge_index)
    data.node_ids = node_ids
    data.node_map = node_map

    return data


if __name__ == "__main__":
    data = load_graph()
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
