---
id: cyclegan
title: CycleGAN
date: 2017-03
tags: [generative, architecture, music]
requires: [gan]
status: gap
summary: Unpaired image translation using cycle consistency — no matching pairs needed, just two collections of images in different styles.
---

# CycleGAN

Pix2pix requires paired training data — for every input image you need the corresponding target. CycleGAN (Zhu et al., 2017) removes this requirement. If you have a collection of horse photos and a collection of zebra photos (no pairs needed), it can learn to translate between them. The key insight is cycle consistency: if you translate A→B→A you should get back to where you started.

## Key ideas

- **Two generators** — G_AB translates domain A to B; G_BA translates B back to A; they're trained together
- **Two discriminators** — D_A judges whether images look like real domain A; D_B does the same for domain B
- **Cycle consistency loss** — |G_BA(G_AB(x)) - x| + |G_AB(G_BA(y)) - y|; forces both generators to be approximate inverses; this acts as an unsupervised pairing signal
- **Identity loss** — optional regulariser: G_AB(y) ≈ y when given an image already in domain B; prevents colour shifts
- **No paired data** — the cycle constraint is enough supervision to learn a sensible mapping without ground-truth pairs
- **Used in bloom** — chip-to-chip style transfer between different synthesiser timbres where paired data doesn't exist; two collections of single-note spectrograms are enough

## Why it matters

CycleGAN extended image translation to the unpaired setting, which is far more common in practice. The cycle consistency principle has been applied to text, audio, and 3D shapes. It's the standard starting point whenever you have two unpaired collections and want to translate between them.
