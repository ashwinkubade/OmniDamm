# ============================================================
# OmniDamm — Diversity Filter
# Ensures generated molecules are structurally diverse
# Uses Morgan fingerprints + Tanimoto similarity
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress RDKit deprecation warnings
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from utils.rdkit_utils import compute_morgan_fingerprint


def diversity_filter(smiles_list: list, threshold: float = 0.4) -> list:
    """
    Filter molecules to keep only structurally diverse set.
    Uses greedy maximum dissimilarity selection.

    Algorithm:
        1. Start with first molecule
        2. For each subsequent molecule, add only if
           Tanimoto similarity to ALL selected < threshold

    Args:
        smiles_list: List of SMILES strings
        threshold:   Max allowed Tanimoto similarity (0.4 = 60% different)

    Returns:
        Diverse subset of input SMILES
    """
    try:
        from rdkit.DataStructs import TanimotoSimilarity
    except ImportError:
        print("[Diversity] RDKit not available — returning all molecules")
        return smiles_list

    if not smiles_list:
        return []

    # Compute fingerprints
    fps = []
    valid_smiles = []
    for smi in smiles_list:
        fp = compute_morgan_fingerprint(smi)
        if fp is not None:
            fps.append(fp)
            valid_smiles.append(smi)

    if not fps:
        return []

    # Greedy diversity selection
    selected_fps    = [fps[0]]
    selected_smiles = [valid_smiles[0]]

    for i in range(1, len(fps)):
        fp  = fps[i]
        smi = valid_smiles[i]

        # Check similarity against all already-selected molecules
        max_sim = max(
            TanimotoSimilarity(fp, sel_fp)
            for sel_fp in selected_fps
        )

        if max_sim < threshold:
            selected_fps.append(fp)
            selected_smiles.append(smi)

    return selected_smiles


def get_diversity_score(smiles_list: list) -> float:
    """
    Compute average pairwise diversity of a molecule set.
    Returns value 0-1 (higher = more diverse).
    """
    try:
        from rdkit.DataStructs import TanimotoSimilarity
    except ImportError:
        return 0.0

    if len(smiles_list) < 2:
        return 1.0

    fps = [compute_morgan_fingerprint(s) for s in smiles_list]
    fps = [fp for fp in fps if fp is not None]

    if len(fps) < 2:
        return 0.0

    similarities = []
    for i in range(len(fps)):
        for j in range(i + 1, len(fps)):
            similarities.append(TanimotoSimilarity(fps[i], fps[j]))

    avg_similarity = sum(similarities) / len(similarities)
    return round(1.0 - avg_similarity, 4)


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Diversity Filter Test ===\n")

    test_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",          # Aspirin
        "CC(=O)Oc1ccccc1C(=O)OC",          # Aspirin methyl ester (similar)
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",      # Ibuprofen (different)
        "CN(C)C(=N)NC(=N)N",               # Metformin (very different)
        "c1ccc2c(c1)cc1ccc3cccc4ccc2c1c34", # Pyrene (different)
    ]

    print(f"Input: {len(test_smiles)} molecules")
    diverse = diversity_filter(test_smiles, threshold=0.4)
    print(f"After diversity filter: {len(diverse)} molecules")
    print(f"Diversity score: {get_diversity_score(diverse):.3f}")
    for s in diverse:
        print(f"  {s[:50]}")