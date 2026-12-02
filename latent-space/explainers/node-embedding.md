# Node Embeddings — What GCNs Learn From Graph Structure

A node embedding is a vector representation of a node that captures its position and neighbourhood in the graph. The goal: nodes that play similar roles in the graph should have similar vectors — close together in embedding space.

---

## Message passing

The core mechanism of a Graph Convolutional Network (GCN) is message passing. At each layer, every node does two things:

1. **Collect** — gather the embeddings of all its direct neighbours
2. **Aggregate** — average them (along with its own embedding), then pass through a linear layer and activation

After two layers, each node's embedding reflects not just its immediate neighbours but its two-hop neighbourhood. The network learns what to pay attention to by adjusting the weights of those linear layers during training.

Formally, one GCN layer is:

```
H' = σ(D̃⁻¹ Ã H W)
```

Where `Ã` is the adjacency matrix with self-loops added, `D̃` is the degree matrix for normalisation, `H` is the current node feature matrix, and `W` is the learnable weight matrix.

---

## Why similar nodes cluster

After training, nodes with similar neighbours end up with similar embeddings. This happens because they receive similar messages — the averaging operation means two nodes with the same neighbourhood structure will produce nearly identical outputs regardless of their initial features.

In an unsupervised setting (autoencoder or node2vec-style), the model is trained to reconstruct the adjacency matrix: nodes that are connected should have high dot products, disconnected ones should not. The embedding space is shaped by this objective.

---

## What we found on the corpus graph

We trained a 2-layer GCN on our 52-node corpus graph. The input features were one-hot encodings of domain tags. After training, t-SNE projection of the learned embeddings showed loose but visible clusters: audio concepts (mel-spectrograms, CNNs, browser inference) grouped together, as did the LLM/transformer stack. Neural Networks sat at the centre — the highest-degree node, connected to almost everything.

The embeddings confirmed what the degree centrality already suggested: a few hub nodes dominate the graph's structure, and most concepts live in their shadow.

---

## Limitations

GCNs over-smooth with too many layers — by layer 4 or 5, most nodes have averaged out their neighbourhood to something similar. For a small graph like ours, two layers is about right.
