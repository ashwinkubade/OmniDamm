# ============================================================
# OmniDamm — ADMET Scorer
# Scores molecules on drug-likeness properties using DeepChem
# ADMET = Absorption, Distribution, Metabolism, Excretion, Toxicity
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils.rdkit_utils import get_mol_properties, validate_smiles

_admet_model = None


def load_admet_model():
    """Load DeepChem ADMET model."""
    global _admet_model
    if _admet_model is not None:
        return _admet_model

    try:
        import deepchem as dc
        print("[ADMET] Loading DeepChem ADMET model...")
        # Use Tox21 model for toxicity prediction
        tasks, datasets, transformers = dc.molnet.load_tox21(
            featurizer="ECFP",
            splitter=None,
        )
        model = dc.models.AttentiveFPModel(
            n_tasks=len(tasks),
            mode="classification",
            batch_size=32,
        )
        _admet_model = (model, tasks, transformers)
        print("[ADMET] ✅ Model loaded")
        return _admet_model

    except Exception as e:
        print(f"[ADMET] DeepChem model load failed: {e}")
        print("[ADMET] Using RDKit-based ADMET scoring as fallback")
        return None


def score_admet(smiles: str) -> dict:
    """
    Score a molecule on ADMET properties.
    Primary: DeepChem model
    Fallback: RDKit descriptor-based scoring

    Returns:
        {
            "absorption":    0.85,  # Oral bioavailability proxy
            "distribution":  0.72,  # BBB permeability proxy
            "metabolism":    0.68,  # CYP stability proxy
            "excretion":     0.80,  # Renal clearance proxy
            "toxicity":      0.75,  # Non-toxic probability
            "overall_score": 0.76,  # Weighted combination
            "qed":           0.72,  # Drug-likeness
            "method":        "rdkit_descriptors"
        }
    """
    if not validate_smiles(smiles):
        return {"overall_score": 0.0, "valid": False}

    # Always use RDKit-based scoring (reliable, no model loading needed)
    return _rdkit_admet_score(smiles)


def _rdkit_admet_score(smiles: str) -> dict:
    """
    RDKit descriptor-based ADMET scoring.
    Uses established QSAR rules to estimate ADMET properties.
    """
    props = get_mol_properties(smiles)
    if not props:
        return {"overall_score": 0.0, "valid": False}

    mw   = props.get("mw", 500)
    logp = props.get("logp", 5)
    hbd  = props.get("hbd", 5)
    hba  = props.get("hba", 10)
    tpsa = props.get("tpsa", 140)
    rot  = props.get("rotatable_bonds", 10)
    qed  = props.get("qed", 0.5)

    # ── Absorption (oral bioavailability proxy) ──
    # Lipinski + TPSA < 140 for good absorption
    absorption = 1.0
    if mw > 500:   absorption -= 0.2
    if logp > 5:   absorption -= 0.2
    if hbd > 5:    absorption -= 0.15
    if tpsa > 140: absorption -= 0.2
    if rot > 10:   absorption -= 0.1
    absorption = max(0.0, absorption)

    # ── Distribution (BBB permeability) ──
    # Small, lipophilic, low TPSA = better CNS penetration
    distribution = 0.5
    if mw < 400:        distribution += 0.2
    if 1 < logp < 3:    distribution += 0.2
    if tpsa < 90:       distribution += 0.2
    if hbd <= 3:        distribution += 0.1
    distribution = min(1.0, distribution)

    # ── Metabolism (CYP stability proxy) ──
    # Moderate logP, no reactive groups = better metabolic stability
    metabolism = 0.7
    if logp > 4:   metabolism -= 0.15
    if rot > 8:    metabolism -= 0.1
    if mw > 450:   metabolism -= 0.1
    metabolism = max(0.0, metabolism)

    # ── Excretion (renal clearance proxy) ──
    excretion = 0.7
    if mw < 300:   excretion += 0.1
    if logp < 2:   excretion += 0.1
    if tpsa > 120: excretion -= 0.15
    excretion = min(1.0, max(0.0, excretion))

    # ── Toxicity (non-toxic probability) ──
    # No structural alerts → higher score
    toxicity = 0.7
    if logp > 4.5: toxicity -= 0.15   # High lipophilicity → toxicity risk
    if mw > 500:   toxicity -= 0.1
    if hba > 8:    toxicity -= 0.1
    toxicity = max(0.0, toxicity)

    # ── Overall ADMET score ──
    overall = (
        absorption   * 0.25 +
        distribution * 0.20 +
        metabolism   * 0.20 +
        excretion    * 0.15 +
        toxicity     * 0.20
    )

    # Boost with QED (holistic drug-likeness)
    overall = overall * 0.7 + qed * 0.3

    return {
        "absorption":    round(absorption, 4),
        "distribution":  round(distribution, 4),
        "metabolism":    round(metabolism, 4),
        "excretion":     round(excretion, 4),
        "toxicity":      round(toxicity, 4),
        "overall_score": round(overall, 4),
        "qed":           round(qed, 4),
        "mw":            mw,
        "logp":          logp,
        "tpsa":          tpsa,
        "method":        "rdkit_descriptors",
        "valid":         True,
    }


def batch_score_admet(smiles_list: list) -> list:
    """Score ADMET for a list of SMILES. Returns list of score dicts."""
    return [score_admet(s) for s in smiles_list]


def filter_by_admet(smiles_list: list, threshold: float = 0.5) -> list:
    """Keep only molecules above ADMET threshold."""
    results = []
    for smiles in smiles_list:
        score = score_admet(smiles)
        if score.get("overall_score", 0) >= threshold:
            results.append((smiles, score))
    return results


# ---- Quick test ----
if __name__ == "__main__":
    print("=== ADMET Scorer Test ===\n")

    test_mols = {
        "Metformin":  "CN(C)C(=N)NC(=N)N",
        "Aspirin":    "CC(=O)Oc1ccccc1C(=O)O",
        "Ibuprofen":  "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "Donepezil":  "COc1cc2c(cc1OC)CC(CC2)CC(=O)Cc3cccnc3",
        "Rapamycin":  "CC1CCC2CC(=O)C(=CC2C1C)C",  # Simplified
    }

    print(f"{'Drug':<15} {'Absorb':<8} {'Distrib':<9} {'Metab':<7} "
          f"{'Excret':<8} {'Tox':<6} {'QED':<6} {'Overall'}")
    print("─" * 75)

    for name, smiles in test_mols.items():
        s = score_admet(smiles)
        print(f"{name:<15} "
              f"{s.get('absorption', 0):<8.3f} "
              f"{s.get('distribution', 0):<9.3f} "
              f"{s.get('metabolism', 0):<7.3f} "
              f"{s.get('excretion', 0):<8.3f} "
              f"{s.get('toxicity', 0):<6.3f} "
              f"{s.get('qed', 0):<6.3f} "
              f"{s.get('overall_score', 0):.3f}")