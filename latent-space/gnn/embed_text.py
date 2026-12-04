"""Generate text embeddings from corpus titles and summaries."""
import json, os, sys
import torch
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(SCRIPT_DIR, '..', 'dist')

def main():
    graph_path = os.path.join(DIST_DIR, 'graph.json')
    with open(graph_path) as f:
        graph = json.load(f)

    nodes = graph['nodes']
    texts = [f"{n['title']}: {n.get('summary', '')}" for n in nodes]

    # TF-IDF → TruncatedSVD to 32 dims
    tfidf = TfidfVectorizer(max_features=500, stop_words='english')
    tfidf_matrix = tfidf.fit_transform(texts)

    n_components = min(32, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1])
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    embeddings = svd.fit_transform(tfidf_matrix)
    embeddings = normalize(embeddings)  # L2 normalise

    # Pad to exactly 32 if fewer components
    if embeddings.shape[1] < 32:
        pad = np.zeros((embeddings.shape[0], 32 - embeddings.shape[1]))
        embeddings = np.hstack([embeddings, pad])

    out_path = os.path.join(DIST_DIR, 'text_embeddings.pt')
    torch.save(torch.tensor(embeddings, dtype=torch.float32), out_path)
    print(f"Text embeddings saved to {out_path}  shape={embeddings.shape}")
    print(f"Explained variance: {svd.explained_variance_ratio_.sum():.2%}")

if __name__ == '__main__':
    main()
