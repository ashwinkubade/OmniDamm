# ============================================================
# OmniDamm — FAISS Vector Store
# Builds and queries FAISS indexes for RAG evidence retrieval
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from ml.embeddings import embed_texts, embed_single


def build_faiss_index(texts: list) -> tuple:
    """
    Build a FAISS flat index from a list of texts.

    Args:
        texts: List of strings to index (abstracts, titles, etc.)

    Returns:
        (index, texts) tuple
        index: FAISS IndexFlatIP (inner product = cosine on normalized vecs)
        texts: original texts list (for retrieval)
    """
    import faiss

    if not texts:
        return None, []

    embeddings = embed_texts(texts)
    dim        = embeddings.shape[1]

    # IndexFlatIP = exact inner product search
    # Works as cosine similarity since embeddings are L2 normalized
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype(np.float32))

    return index, texts


def retrieve_relevant(query: str, index, texts: list,
                      top_k: int = 5) -> list:
    """
    Retrieve top-k most relevant texts for a query.

    Args:
        query:  Query string
        index:  FAISS index
        texts:  Original texts list
        top_k:  Number of results to return

    Returns:
        [
            {
                "text":  "abstract text...",
                "score": 0.87,
                "rank":  1,
            },
            ...
        ]
    """
    if index is None or not texts:
        return []

    query_vec = embed_single(query).reshape(1, -1).astype(np.float32)
    top_k     = min(top_k, len(texts))

    scores, indices = index.search(query_vec, top_k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
        if idx < 0 or idx >= len(texts):
            continue
        results.append({
            "text":  texts[idx],
            "score": float(score),
            "rank":  rank + 1,
        })

    return results


def build_drug_evidence_index(drug_name: str, disease_name: str,
                               abstracts: list) -> tuple:
    """
    Build a FAISS index specifically for drug-disease evidence.
    Indexes abstract texts for a specific drug-disease pair.

    Args:
        drug_name:    e.g. "Metformin"
        disease_name: e.g. "Alzheimer disease"
        abstracts:    list of abstract dicts from pubmed.py

    Returns:
        (index, texts, metadata) tuple
    """
    if not abstracts:
        return None, [], []

    texts    = [ab.get("text", "") for ab in abstracts if ab.get("text")]
    metadata = [
        {
            "pmid":    ab.get("pmid", ""),
            "title":   ab.get("title", ""),
            "year":    ab.get("year", 0),
            "journal": ab.get("journal", ""),
        }
        for ab in abstracts if ab.get("text")
    ]

    index, indexed_texts = build_faiss_index(texts)
    return index, indexed_texts, metadata


# ---- Quick test ----
if __name__ == "__main__":
    print("=== FAISS Store Test ===\n")

    sample_texts = [
        "Metformin activates AMPK and reduces amyloid-beta in Alzheimer models.",
        "Donepezil inhibits acetylcholinesterase improving cognition in AD patients.",
        "Rapamycin inhibits mTOR pathway showing neuroprotective effects.",
        "Memantine blocks NMDA receptors reducing glutamate excitotoxicity.",
        "Aspirin reduces inflammation through COX inhibition.",
        "Insulin resistance correlates with amyloid accumulation in the brain.",
    ]

    print(f"[1] Building FAISS index from {len(sample_texts)} texts...")
    index, texts = build_faiss_index(sample_texts)
    print(f"  Index built: {index.ntotal} vectors")

    print(f"\n[2] Querying: 'AMPK activation and neuroprotection'")
    results = retrieve_relevant(
        "AMPK activation and neuroprotection in Alzheimer disease",
        index, texts, top_k=3
    )
    for r in results:
        print(f"  Rank {r['rank']} (score={r['score']:.3f}): {r['text'][:70]}...")