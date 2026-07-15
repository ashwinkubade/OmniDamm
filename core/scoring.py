# ============================================================
# OmniDamm — Scoring Utilities
# Weighted omics integration + final candidate scoring
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OMICS_WEIGHTS, SCORING_WEIGHTS


def compute_target_score(gene_symbol: str, genomics: list,
                         transcriptomics: list, proteomics: dict) -> float:
    """
    Integrate all omics layers into a single target score.

    Formula:
        score = (genomics × 0.40) + (transcriptomics × 0.35) + (proteomics × 0.25)

    Returns float 0.0 – 1.0
    """
    # ── Genomics score ──
    g_score = 0.0
    for g in genomics:
        if g.get("gene_symbol") == gene_symbol:
            g_score = float(g.get("score", 0))
            break

    # ── Transcriptomics score ──
    t_score = 0.0
    for t in transcriptomics:
        if t.get("gene_symbol") == gene_symbol:
            t_score = float(t.get("expression_score", 0))
            break

    # ── Proteomics score ──
    p_score = 0.0
    if gene_symbol in proteomics:
        p = proteomics[gene_symbol]
        if p.get("found"):
            has_structure = 0.4 if p.get("has_structure") else 0.0
            druggable     = 0.4 if p.get("druggable")     else 0.0
            has_function  = 0.2 if p.get("function")      else 0.0
            p_score       = has_structure + druggable + has_function

    # ── Weighted combination ──
    final = (
        g_score * OMICS_WEIGHTS["genomics"]
      + t_score * OMICS_WEIGHTS["transcriptomics"]
      + p_score * OMICS_WEIGHTS["proteomics"]
    )
    return round(min(final, 1.0), 4)


def compute_druggability_score(gene_symbol: str, proteomics: dict) -> float:
    """
    Score how druggable a target is (0.0 - 1.0).
    Used to classify drugged vs undrugged targets.
    """
    if gene_symbol not in proteomics:
        return 0.0
    p = proteomics[gene_symbol]
    if not p.get("found"):
        return 0.0

    score = 0.0
    if p.get("has_structure"):  score += 0.35
    if p.get("druggable"):      score += 0.35
    if p.get("function"):       score += 0.15
    if p.get("pathways"):       score += 0.15
    return round(score, 4)


def compute_final_score(candidate: dict) -> float:
    """
    Compute unified final score for a drug candidate.
    Works for both repurposed drugs and novel molecules.

    candidate dict must have:
        candidate_type:    "repurposed" or "novel"
        omics_overlap:     float 0-1
        target_confidence: float 0-1
        literature_score:  float 0-1
        admet_score:       float 0-1  (novel only)
    """
    ctype  = candidate.get("candidate_type", "repurposed")
    weights = SCORING_WEIGHTS.get(ctype, SCORING_WEIGHTS["repurposed"])

    score = 0.0
    for key, weight in weights.items():
        score += float(candidate.get(key, 0)) * weight

    return round(min(score, 1.0), 4)


def rank_candidates(candidates: list) -> list:
    """Sort all candidates by final_score descending."""
    return sorted(candidates, key=lambda x: x.get("final_score", 0), reverse=True)


def normalize_scores(values: list) -> list:
    """Min-max normalize a list of floats to 0-1 range."""
    if not values:
        return values
    mn, mx = min(values), max(values)
    if mx == mn:
        return [0.5] * len(values)
    return [(v - mn) / (mx - mn) for v in values]