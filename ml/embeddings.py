# ============================================================
# OmniDamm — Embeddings Module
# Uses SPECTER (biomedical-trained sentence transformer)
# for embedding PubMed abstracts
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

_embedder = None


def load_embedder(model_name: str = "allenai-specter"):
    """
    Load sentence transformer model.
    SPECTER is trained on scientific papers — ideal for PubMed abstracts.
    Falls back to a general model if SPECTER unavailable.
    """
    global _embedder
    if _embedder is not None:
        return _embedder

    from sentence_transformers import SentenceTransformer

    models_to_try = [
        "allenai-specter",
        "sentence-transformers/allenai-specter",
        "all-MiniLM-L6-v2",   # Fallback — smaller but fast
    ]

    for model in models_to_try:
        try:
            print(f"[Embeddings] Loading {model}...")
            _embedder = SentenceTransformer(model)
            print(f"[Embeddings] ✅ Loaded {model}")
            return _embedder
        except Exception as e:
            print(f"[Embeddings] {model} failed: {e}")
            continue

    raise RuntimeError("[Embeddings] No embedding model could be loaded")


def embed_texts(texts: list, batch_size: int = 32) -> np.ndarray:
    """
    Embed a list of text strings into vectors.

    Args:
        texts:      List of strings to embed
        batch_size: Processing batch size

    Returns:
        numpy array of shape (len(texts), embedding_dim)
    """
    embedder = load_embedder()

    if not texts:
        return np.array([])

    embeddings = embedder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 10,
        convert_to_numpy=True,
        normalize_embeddings=True,   # L2 normalize for cosine similarity
    )
    return embeddings


def embed_single(text: str) -> np.ndarray:
    """Embed a single text string."""
    return embed_texts([text])[0]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    if vec_a.ndim == 1:
        vec_a = vec_a.reshape(1, -1)
    if vec_b.ndim == 1:
        vec_b = vec_b.reshape(1, -1)
    dot   = float(np.dot(vec_a, vec_b.T).flatten()[0])
    norms = float(np.linalg.norm(vec_a) * np.linalg.norm(vec_b))
    return dot / norms if norms > 0 else 0.0


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Embeddings Test ===\n")

    texts = [
        "Metformin reduces amyloid-beta accumulation in Alzheimer disease models",
        "Donepezil inhibits acetylcholinesterase for treating Alzheimer disease",
        "Insulin resistance is associated with type 2 diabetes mellitus",
    ]

    print(f"[1] Embedding {len(texts)} texts...")
    embeddings = embed_texts(texts)
    print(f"  Shape: {embeddings.shape}")
    print(f"  Dim:   {embeddings.shape[1]}")

    print(f"\n[2] Cosine similarity test...")
    sim_12 = cosine_similarity(embeddings[0], embeddings[1])
    sim_13 = cosine_similarity(embeddings[0], embeddings[2])
    print(f"  Alzheimer text 1 vs 2 (should be HIGH): {sim_12:.3f}")
    print(f"  Alzheimer text 1 vs diabetes (should be LOW): {sim_13:.3f}")