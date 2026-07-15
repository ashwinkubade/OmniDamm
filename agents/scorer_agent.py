# ============================================================
# OmniDamm — Scorer Agent
# Agent 6: Unified ranking of ALL candidates
# Repurposed drugs + novel molecules ranked together
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.scoring import compute_final_score, rank_candidates
from config import SCORING_WEIGHTS


def score_repurposed(candidate: dict) -> dict:
    """
    Compute final score for a repurposed drug candidate.

    Formula:
        final = omics_overlap      × 0.35
              + target_confidence  × 0.30
              + literature_score   × 0.35
    """
    omics_overlap     = float(candidate.get("omics_overlap", 0))
    target_confidence = float(candidate.get("target_confidence", 0))
    literature_score  = float(candidate.get("literature_score", 0))

    # If no literature score yet, use repurposing score as proxy
    if literature_score == 0:
        literature_score = float(candidate.get("repurposing_score", 0)) * 0.8

    weights = SCORING_WEIGHTS["repurposed"]
    final   = (
        omics_overlap     * weights["omics_overlap"] +
        target_confidence * weights["target_confidence"] +
        literature_score  * weights["literature_score"]
    )

    candidate["final_score"]     = round(min(final, 1.0), 4)
    candidate["candidate_type"]  = "repurposed"
    candidate["score_breakdown"] = {
        "omics_overlap":     round(omics_overlap, 4),
        "target_confidence": round(target_confidence, 4),
        "literature_score":  round(literature_score, 4),
    }
    return candidate


def score_novel(candidate: dict) -> dict:
    """
    Compute final score for a novel molecule candidate.

    Formula:
        final = omics_overlap      × 0.30
              + target_confidence  × 0.25
              + admet_score        × 0.25
              + literature_score   × 0.20
    """
    omics_overlap     = float(candidate.get("omics_overlap", 0))
    target_confidence = float(candidate.get("target_confidence", 0))
    admet_score       = float(candidate.get("admet_score", 0))
    literature_score  = float(candidate.get("literature_score", 0))

    # For novel molecules: estimate omics overlap from target gene score
    if omics_overlap == 0:
        target_gene    = candidate.get("target_gene", "")
        disease_scores = candidate.get("_disease_scores", {})
        omics_overlap  = float(disease_scores.get(target_gene, 0.3))

    # Target confidence from omics score of the undrugged target
    if target_confidence == 0:
        target_confidence = omics_overlap * 0.8

    weights = SCORING_WEIGHTS["novel"]
    final   = (
        omics_overlap     * weights["omics_overlap"] +
        target_confidence * weights["target_confidence"] +
        admet_score       * weights["admet_score"] +
        literature_score  * weights["literature_score"]
    )

    candidate["final_score"]     = round(min(final, 1.0), 4)
    candidate["candidate_type"]  = "novel"
    candidate["score_breakdown"] = {
        "omics_overlap":     round(omics_overlap, 4),
        "target_confidence": round(target_confidence, 4),
        "admet_score":       round(admet_score, 4),
        "literature_score":  round(literature_score, 4),
    }
    return candidate


def run_scorer_agent(state: dict) -> dict:
    """
    Master agent function called by LangGraph.
    Scores and ranks ALL candidates together.

    State in:
        state["repurposed_drugs"]:  repurposed candidates
        state["novel_molecules"]:   novel molecule candidates
        state["disease_signature"]: for target scores

    State out:
        state["unified_candidates"]: all candidates ranked by final_score
    """
    print("\n" + "="*55)
    print("  AGENT 6: SCORER AGENT")
    print("="*55)

    repurposed_drugs  = state.get("repurposed_drugs", [])
    novel_molecules   = state.get("novel_molecules", [])
    disease_signature = state.get("disease_signature", {})
    target_scores     = disease_signature.get("target_scores", {})

    print(f"[ScorerAgent] Scoring {len(repurposed_drugs)} repurposed + "
          f"{len(novel_molecules)} novel candidates")

    # ── Score repurposed drugs ──
    scored_repurposed = []
    for drug in repurposed_drugs:
        scored = score_repurposed(dict(drug))
        scored_repurposed.append(scored)

    # ── Score novel molecules ──
    scored_novel = []
    for mol in novel_molecules:
        mol_copy = dict(mol)
        mol_copy["_disease_scores"] = target_scores  # Pass for scoring
        scored = score_novel(mol_copy)
        scored_novel.append(scored)

    # ── Merge and rank all together ──
    all_candidates = scored_repurposed + scored_novel
    ranked         = sorted(
        all_candidates,
        key=lambda x: x.get("final_score", 0),
        reverse=True
    )

    # Clean up internal field
    for c in ranked:
        c.pop("_disease_scores", None)

    state["unified_candidates"] = ranked

    print(f"[ScorerAgent] ✅ {len(ranked)} candidates ranked")
    print(f"\n  Top 5 candidates:")
    print(f"  {'Rank':<5} {'Name':<30} {'Type':<12} {'Score'}")
    print(f"  {'─'*60}")
    for i, c in enumerate(ranked[:5], 1):
        name  = c.get("drug_name", c.get("name", "Unknown"))[:28]
        ctype = c.get("candidate_type", "unknown")
        score = c.get("final_score", 0)
        print(f"  {i:<5} {name:<30} {ctype:<12} {score:.4f}")

    return state


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Scorer Agent Test ===\n")

    mock_state = {
        "disease_signature": {
            "target_scores": {
                "APP": 0.872, "PSEN1": 0.867, "APOE": 0.770,
                "GRIN1": 0.704, "ACHE": 0.560, "PSEN2": 0.818,
                "SORL1": 0.650,
            }
        },
        "repurposed_drugs": [
            {
                "drug_name":         "LECANEMAB",
                "omics_overlap":     1.000,
                "target_confidence": 0.838,
                "repurposing_score": 0.936,
                "literature_score":  0.820,
                "approved":          True,
                "targets_hit":       ["APP", "APOE"],
            },
            {
                "drug_name":         "DONEPEZIL",
                "omics_overlap":     0.857,
                "target_confidence": 0.665,
                "repurposing_score": 0.835,
                "literature_score":  0.751,
                "approved":          True,
                "targets_hit":       ["ACHE", "APOE"],
            },
            {
                "drug_name":         "METFORMIN",
                "omics_overlap":     0.429,
                "target_confidence": 0.600,
                "repurposing_score": 0.620,
                "literature_score":  0.837,
                "approved":          True,
                "targets_hit":       ["CDK5"],
            },
        ],
        "novel_molecules": [
            {
                "drug_name":    "NV-PSEN2-003",
                "name":         "NV-PSEN2-003",
                "target_gene":  "PSEN2",
                "admet_score":  0.872,
                "literature_score": 0.0,
                "smiles":       "c1ccc(cc1)C2CC(=O)N(CCNC2=O)c3ccccc3",
            },
            {
                "drug_name":    "NV-SORL1-006",
                "name":         "NV-SORL1-006",
                "target_gene":  "SORL1",
                "admet_score":  0.872,
                "literature_score": 0.0,
                "smiles":       "c1ccc(cc1)C2CC(=O)N(CCNC2=O)c3ccccc3",
            },
        ],
        "errors":   [],
        "warnings": [],
    }

    result    = run_scorer_agent(mock_state)
    ranked    = result.get("unified_candidates", [])

    print(f"\n── Full Ranked List ──")
    print(f"{'Rank':<5} {'Name':<30} {'Type':<12} {'Final':<8} {'Breakdown'}")
    print("─" * 85)
    for i, c in enumerate(ranked, 1):
        name  = c.get("drug_name", c.get("name", ""))[:28]
        ctype = c.get("candidate_type", "")
        score = c.get("final_score", 0)
        bd    = c.get("score_breakdown", {})
        print(f"{i:<5} {name:<30} {ctype:<12} {score:<8.4f} "
              f"omics={bd.get('omics_overlap',0):.3f} "
              f"conf={bd.get('target_confidence',0):.3f} "
              f"lit={bd.get('literature_score',0):.3f}")