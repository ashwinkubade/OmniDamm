# ============================================================
# OmniDamm — Repurposing Agent
# Agent 3: Finds existing drugs for drugged disease targets
# Sources: DGIdb (drug-gene) + ChEMBL/PubChem (bioactivity)
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apis.dgidb  import get_drugs_for_genes, get_gene_categories
from apis.chembl import search_drug_by_name, get_target_by_gene, get_drugs_for_target
from config import PIPELINE, SCORING_WEIGHTS


# ============================================================
# DRUG FETCHING
# ============================================================

def fetch_drugs_for_targets(drugged_targets: list) -> dict:
    """
    Fetch all known drugs for a list of drugged targets.
    Uses DGIdb as primary source (batch GraphQL call).

    Args:
        drugged_targets: ["APP", "PSEN1", "APOE", ...]

    Returns:
        {
            "APP":   [{"drug_name": "BUNTANETAP", "approved": True, ...}],
            "APOE":  [...],
            ...
        }
    """
    print(f"[RepurposingAgent] Fetching drugs for {len(drugged_targets)} targets...")
    drug_map = get_drugs_for_genes(drugged_targets)

    total = sum(len(v) for v in drug_map.values())
    print(f"[RepurposingAgent] Found {total} drug-gene interactions")
    return drug_map


def enrich_with_chembl(drug_name: str) -> dict:
    """
    Enrich a drug with ChEMBL/PubChem metadata.
    Gets SMILES, MW, max phase, mechanism.

    Returns dict with drug properties or empty dict if not found.
    """
    try:
        info = search_drug_by_name(drug_name)
        return info or {}
    except Exception as e:
        print(f"[RepurposingAgent] ChEMBL enrich error for {drug_name}: {e}")
        return {}


# ============================================================
# SCORING
# ============================================================

def score_repurposing_candidate(drug_name: str, drug_interactions: list,
                                 disease_signature: dict) -> dict:
    """
    Score a drug candidate for repurposing potential.

    Factors:
        omics_overlap:     how many high-confidence targets it hits
        target_confidence: avg omics score of targets it hits
        clinical_score:    approved > phase3 > phase2 > experimental
        mechanism_score:   inhibitor/antagonist weighted higher

    Returns:
        {
            "drug_name":        "METFORMIN",
            "targets_hit":      ["MTOR", "AMPK"],
            "omics_overlap":    0.82,
            "target_confidence": 0.71,
            "clinical_score":   1.0,
            "mechanism_score":  0.8,
            "repurposing_score": 0.84,
            "interaction_types": ["inhibitor"],
            "approved":         True,
        }
    """
    target_scores = disease_signature.get("target_scores", {})

    # Which disease targets does this drug hit?
    targets_hit  = []
    mechanisms   = []
    approved     = False
    max_phase    = 0

    for ix in drug_interactions:
        if ix.get("drug_name", "").upper() == drug_name.upper():
            gene = ix.get("gene_symbol", "")
            if gene in target_scores and gene not in targets_hit:
                targets_hit.append(gene)
            mechanisms.extend(ix.get("interaction_types", []))
            if ix.get("approved"):
                approved  = True
                max_phase = 4

    if not targets_hit:
        return {}

    # ── omics_overlap: fraction of top targets hit ──
    top_n         = len(target_scores)
    omics_overlap = len(targets_hit) / max(top_n, 1)
    omics_overlap = min(omics_overlap * 3, 1.0)  # Scale up — even 1 hit matters

    # ── target_confidence: avg score of targets hit ──
    hit_scores       = [float(target_scores.get(g, 0)) for g in targets_hit]
    target_confidence = sum(hit_scores) / len(hit_scores) if hit_scores else 0.0

    # ── clinical_score: based on approval status ──
    if approved or max_phase >= 4:
        clinical_score = 1.0
    elif max_phase >= 3:
        clinical_score = 0.75
    elif max_phase >= 2:
        clinical_score = 0.5
    elif max_phase >= 1:
        clinical_score = 0.25
    else:
        clinical_score = 0.1

    # ── mechanism_score: inhibitors/antagonists score higher ──
    high_value_mechs = {"inhibitor", "antagonist", "blocker",
                        "inverse agonist", "negative modulator"}
    mech_set = {m.lower() for m in mechanisms}
    if mech_set & high_value_mechs:
        mechanism_score = 0.9
    elif mechanisms:
        mechanism_score = 0.6
    else:
        mechanism_score = 0.4

    # ── repurposing_score: weighted combination ──
    repurposing_score = (
        omics_overlap      * 0.35 +
        target_confidence  * 0.30 +
        clinical_score     * 0.20 +
        mechanism_score    * 0.15
    )

    return {
        "drug_name":          drug_name,
        "candidate_type":     "repurposed",
        "targets_hit":        targets_hit,
        "omics_overlap":      round(omics_overlap, 4),
        "target_confidence":  round(target_confidence, 4),
        "clinical_score":     round(clinical_score, 4),
        "mechanism_score":    round(mechanism_score, 4),
        "repurposing_score":  round(repurposing_score, 4),
        "interaction_types":  list(set(mechanisms)),
        "approved":           approved,
        "max_phase":          max_phase,
        "literature_evidence": None,  # Filled by RAG agent
        "final_score":        0.0,    # Filled by scorer agent
    }


def find_pathway_drugs(disease_signature: dict, drug_map: dict) -> list:
    """
    Find drugs that hit genes in the same biological pathways
    as disease targets — even if not direct target hits.
    Weaker signal but valid repurposing evidence.

    Returns list of additional candidate drug names.
    """
    pathways     = disease_signature.get("top_pathways", [])
    target_scores = disease_signature.get("target_scores", {})
    pathway_genes = set()

    for p in pathways[:3]:  # Top 3 pathways
        for gene in p.get("genes", []):
            pathway_genes.add(gene)

    # Find drugs hitting pathway genes not already in top targets
    pathway_candidates = []
    for gene in pathway_genes:
        if gene not in target_scores and gene in drug_map:
            for drug in drug_map[gene]:
                pathway_candidates.append(drug.get("drug_name", ""))

    return list(set(pathway_candidates))


# ============================================================
# MASTER AGENT FUNCTION
# ============================================================

def run_repurposing_agent(state: dict) -> dict:
    """
    Master agent function called by LangGraph.

    State in:
        state["disease_signature"]: ranked targets + classifications
        state["knowledge_graph"]:   existing graph to extend

    State out:
        state["repurposed_drugs"]:  ranked repurposed candidates
        state["knowledge_graph"]:   graph extended with drug nodes
    """
    print("\n" + "="*55)
    print("  AGENT 3: REPURPOSING AGENT")
    print("="*55)

    disease_signature = state.get("disease_signature", {})
    drugged_targets   = disease_signature.get("drugged_targets", [])

    if not drugged_targets:
        state["warnings"].append("RepurposingAgent: No drugged targets found")
        return state

    # ── Step 1: Fetch drugs for all drugged targets ──
    drug_map = fetch_drugs_for_targets(drugged_targets)

    # ── Step 2: Collect all unique drug names ──
    all_drugs = {}
    for gene, interactions in drug_map.items():
        for ix in interactions:
            drug_name = ix.get("drug_name", "").upper()
            if not drug_name:
                continue
            if drug_name not in all_drugs:
                all_drugs[drug_name] = []
            all_drugs[drug_name].append({**ix, "gene_symbol": gene})

    print(f"[RepurposingAgent] {len(all_drugs)} unique drugs found")

    # ── Step 3: Score each drug ──
    print("[RepurposingAgent] Scoring candidates...")
    candidates = []

    for drug_name, interactions in all_drugs.items():
        scored = score_repurposing_candidate(
            drug_name, interactions, disease_signature
        )
        if scored and scored.get("repurposing_score", 0) > 0.1:
            candidates.append(scored)

    # ── Step 4: Sort and cap ──
    candidates.sort(key=lambda x: x["repurposing_score"], reverse=True)
    max_drugs  = PIPELINE["max_repurposed"]
    candidates = candidates[:max_drugs]

    print(f"[RepurposingAgent] Enriching {len(candidates)} candidates with drug metadata...")

    for drug in candidates:

        # Ensure every candidate has these fields
        drug.setdefault("smiles", "")
        drug.setdefault("chembl_id", "")
        drug.setdefault("molecular_weight", 0)
        drug.setdefault("molecular_formula", "")
        drug.setdefault("alogp", 0)
        drug.setdefault("clinical_score", 0)

        meta = enrich_with_chembl(drug["drug_name"])

        if meta:
            drug["smiles"] = meta.get("smiles", "")
            drug["chembl_id"] = meta.get("chembl_id", "")
            drug["molecular_weight"] = meta.get("molecular_weight", 0)
            drug["molecular_formula"] = meta.get("molecular_formula", "")
            drug["alogp"] = meta.get("alogp", 0)

            if meta.get("max_phase", 0) > drug.get("max_phase", 0):
                drug["max_phase"] = meta["max_phase"]
                drug["clinical_score"] = 1.0

        else:
            print(f"[RepurposingAgent] ⚠ No PubChem/ChEMBL match for {drug['drug_name']}")

    # ── Step 6: Add drug nodes to knowledge graph ──
    G = state.get("knowledge_graph")
    if G is not None:
        from core.knowledge_graph import add_drug_nodes
        G = add_drug_nodes(G, candidates, [])
        state["knowledge_graph"] = G
        print(f"[RepurposingAgent] Drug nodes added to knowledge graph")

    state["repurposed_drugs"] = candidates

    print(f"\n[RepurposingAgent] ✅ Complete:")
    print(f"  Total candidates:  {len(candidates)}")
    if candidates:
        top = candidates[0]
        print(f"  Top candidate:     {top['drug_name']} "
              f"(score={top['repurposing_score']:.3f})")
        print(f"  Targets hit:       {top['targets_hit']}")
        print(f"  Approved:          {top['approved']}")

    return state


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Repurposing Agent Test ===\n")

    mock_state = {
        "disease_signature": {
            "top_targets":     ["APP", "PSEN1", "APOE", "GRIN1", "ACHE",
                                "CDK5", "ADAM10"],
            "target_scores":   {
                "APP":    0.872, "PSEN1": 0.867, "APOE":  0.770,
                "GRIN1":  0.704, "ACHE":  0.560, "CDK5":  0.600,
                "ADAM10": 0.580,
            },
            "drugged_targets":   ["APP", "PSEN1", "APOE", "GRIN1",
                                  "ACHE", "CDK5", "ADAM10"],
            "undrugged_targets": ["PSEN2", "SORL1"],
            "top_pathways": [
                {"name": "Alzheimer disease", "fdr": 2.59e-14,
                 "genes": ["APP", "PSEN1", "APOE", "CDK5"]},
            ],
            "disease_name": "Alzheimer disease",
        },
        "knowledge_graph": None,
        "errors":   [],
        "warnings": [],
    }

    result     = run_repurposing_agent(mock_state)
    candidates = result.get("repurposed_drugs", [])

    print(f"\n── Top 10 Repurposed Drug Candidates ──")
    print(f"{'Rank':<5} {'Drug':<25} {'Score':<8} {'Targets':<30} {'Approved'}")
    print("─" * 80)
    for i, drug in enumerate(candidates[:10], 1):
        targets = ", ".join(drug["targets_hit"][:3])
        print(f"{i:<5} {drug['drug_name']:<25} "
              f"{drug['repurposing_score']:<8.3f} "
              f"{targets:<30} {drug['approved']}")

    print(f"\n── Score Breakdown (Top 3) ──")
    for drug in candidates[:3]:
        print(f"\n  {drug['drug_name']}")
        print(f"    omics_overlap:     {drug['omics_overlap']:.3f}")
        print(f"    target_confidence: {drug['target_confidence']:.3f}")
        print(f"    clinical_score:    {drug['clinical_score']:.3f}")
        print(f"    mechanism_score:   {drug['mechanism_score']:.3f}")
        print(f"    SMILES:            {drug.get('smiles', 'N/A')[:40]}")