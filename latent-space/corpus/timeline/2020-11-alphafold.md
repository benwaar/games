---
id: alphafold
title: "AlphaFold 2"
date: 2020-11
tags: [paper, biology, gnn, foundations]
relates: [gnn, attention, transformers]
summary: DeepMind's AlphaFold 2 solves protein structure prediction, a 50-year grand challenge in biology.
---

# AlphaFold 2 (2020)

DeepMind's AlphaFold 2 competed in the 14th Critical Assessment of Protein Structure Prediction (CASP14) and produced structures with accuracy comparable to experimental methods. The model combines multiple sequence alignments with an Evoformer — a stack of transformer-like blocks that reason over both sequence and pairwise residue relationships — followed by a structure module that places atoms in 3D space.

The protein structure prediction problem had been considered unsolved for 50 years.

## Impact

- Solved a core problem in structural biology with immediate implications for drug discovery
- Demonstrated that deep learning could reason over structured biological data at scale
- AlphaFold DB released predicted structures for nearly every known protein (200M+)
- Graph neural network and attention-based reasoning applied to molecular biology became active research areas
