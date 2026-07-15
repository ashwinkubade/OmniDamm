# ============================================================
# OmniDamm — Omics Fetcher Agent
# Agent 1: Fetches all omics layers for a resolved disease
# Genomics (DisGeNET/OT) + Transcriptomics (OT expression)
# + Proteomics (UniProt) + PPI Network (STRING)
# ============================================================

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apis.disgenet   import search_disease_by_name, get_disease_genes
from apis.opentargets import get_disease_targets, get_target_expression
from apis.uniprot    import batch_fetch_proteins
from apis.string_api import get_ppi_network, get_functional_enrichment
from config import PIPELINE, API_LIMITS


# ============================================================
# LAYER 1 — GENOMICS
# ============================================================

def fetch_genomics(disease_ids: dict) -> list:
    """
    Fetch genomics layer: disease-gene associations with scores.
    Primary: DisGeNET (with OpenTargets fallback built-in).

    Returns:
        [
            {
                "gene_symbol": "APOE",
                "score": 0.91,
                "ei": 1.0,
                "pmid_count": 234,
                "source": "disgenet"
            },
            ...
        ]
    """
    print("[OmicsFetcher] Fetching genomics layer...")

    disease_id   = disease_ids.get("opentargets_id", "")
    disease_name = disease_ids.get("canonical_name", "")

    # search_disease_by_name returns list — use first result
    results = search_disease_by_name(disease_name)
    if not results:
        print("[OmicsFetcher] No disease found for genomics")
        return []

    genes = get_disease_genes(
        disease_id   = results[0]["disease_id"],
        disease_name = disease_name,
        min_score    = API_LIMITS["disgenet_min_score"],
    )

    # Cap at max genes
    genes = genes[:API_LIMITS["disgenet_max_genes"]]
    print(f"[OmicsFetcher] Genomics: {len(genes)} genes fetched")
    return genes


# ============================================================
# LAYER 2 — TRANSCRIPTOMICS
# ============================================================

def fetch_transcriptomics(disease_ids: dict, top_genes: list) -> list:
    """
    Fetch transcriptomics layer: expression scores per gene.
    Uses OpenTargets disease-target evidence (rna_expression scores).

    Args:
        disease_ids: Resolved disease IDs
        top_genes:   Gene list from genomics layer

    Returns:
        [
            {
                "gene_symbol": "APOE",
                "expression_score": 0.54,
                "direction": "up",
                "target_id": "ENSG00000130203"
            },
            ...
        ]
    """
    print("[OmicsFetcher] Fetching transcriptomics layer...")

    efo_id  = disease_ids.get("opentargets_id", "")
    if not efo_id:
        return []

    targets = get_disease_targets(efo_id, max_targets=PIPELINE["max_targets"] * 2)

    # Build gene → expression score map
    gene_set = {g["gene_symbol"] for g in top_genes}
    results  = []

    for t in targets:
        gene   = t.get("gene_symbol", "")
        escore = float(t.get("expression_score", 0))

        # Include if in our genomics gene set OR has high expression score
        if gene in gene_set or escore > 0.3:
            results.append({
                "gene_symbol":      gene,
                "expression_score": escore,
                "direction":        "up" if escore > 0.5 else "neutral",
                "target_id":        t.get("target_id", ""),
                "overall_score":    float(t.get("overall_score", 0)),
            })

    print(f"[OmicsFetcher] Transcriptomics: {len(results)} genes with expression data")
    return results


# ============================================================
# LAYER 3 — PROTEOMICS
# ============================================================

def fetch_proteomics(top_genes: list) -> dict:
    """
    Fetch proteomics layer: protein metadata + druggability.
    Uses UniProt for each top gene.

    Args:
        top_genes: List of gene dicts from genomics layer

    Returns:
        {
            "APOE": {
                "uniprot_id": "P02649",
                "protein_name": "Apolipoprotein E",
                "druggable": True,
                "has_structure": True,
                "pathways": [...],
                "function": "..."
            },
            ...
        }
    """
    print("[OmicsFetcher] Fetching proteomics layer...")

    # Only fetch for top N genes to avoid too many API calls
    max_genes   = min(len(top_genes), PIPELINE["max_targets"])
    gene_symbols = [g["gene_symbol"] for g in top_genes[:max_genes]]

    proteins = batch_fetch_proteins(gene_symbols)

    found = sum(1 for v in proteins.values() if v.get("found"))
    print(f"[OmicsFetcher] Proteomics: {found}/{len(gene_symbols)} proteins found")
    return proteins


# ============================================================
# LAYER 4 — PPI NETWORK
# ============================================================

def fetch_ppi_network(top_genes: list) -> dict:
    """
    Fetch protein-protein interaction network from STRING.

    Args:
        top_genes: List of gene dicts

    Returns:
        {
            "interactions": [
                {"gene_a": "APOE", "gene_b": "APP", "score": 0.999},
                ...
            ],
            "enrichment": {
                "KEGG": [...],
                "GO_Process": [...],
            }
        }
    """
    print("[OmicsFetcher] Fetching PPI network from STRING...")

    gene_symbols = [g["gene_symbol"] for g in top_genes[:20]]  # STRING limit
    if not gene_symbols:
        return {"interactions": [], "enrichment": {}}

    interactions = get_ppi_network(gene_symbols)
    print(f"[OmicsFetcher] PPI: {len(interactions)} interactions found")

    # Get pathway enrichment
    print("[OmicsFetcher] Fetching pathway enrichment...")
    enrichment = get_functional_enrichment(gene_symbols)
    kegg_count = len(enrichment.get("KEGG", []))
    print(f"[OmicsFetcher] Enrichment: {kegg_count} KEGG pathways found")

    return {
        "interactions": interactions,
        "enrichment":   enrichment,
    }


# ============================================================
# MASTER AGENT FUNCTION
# ============================================================

def run_omics_fetcher(state: dict) -> dict:
    """
    Master agent function called by LangGraph.
    Takes state with disease_ids, returns state with raw_omics.

    State in:
        state["disease_ids"]: resolved disease dict

    State out:
        state["raw_omics"]: {
            "genomics":        [...],
            "transcriptomics": [...],
            "proteomics":      {...},
            "ppi_network":     {...},
        }
    """
    print("\n" + "="*55)
    print("  AGENT 1: OMICS FETCHER")
    print("="*55)

    disease_ids   = state.get("disease_ids", {})
    data_richness = state.get("data_richness", "MEDIUM")

    if not disease_ids:
        state["errors"].append("OmicsFetcher: No disease_ids in state")
        return state

    # Adjust thresholds based on data richness
    if data_richness == "LOW":
        API_LIMITS["disgenet_min_score"] = 0.1  # Lower bar for rare diseases
        print("[OmicsFetcher] Rare disease mode — lowering score thresholds")

    # ── Layer 1: Genomics ──
    genomics = fetch_genomics(disease_ids)
    if not genomics:
        state["warnings"].append("OmicsFetcher: No genomics data found")

    # ── Layer 2: Transcriptomics ──
    transcriptomics = fetch_transcriptomics(disease_ids, genomics)

    # ── Layer 3: Proteomics ──
    proteomics = fetch_proteomics(genomics) if genomics else {}

    # ── Layer 4: PPI Network ──
    ppi = fetch_ppi_network(genomics) if genomics else {"interactions": [], "enrichment": {}}

    # ── Assemble raw_omics ──
    state["raw_omics"] = {
        "genomics":        genomics,
        "transcriptomics": transcriptomics,
        "proteomics":      proteomics,
        "ppi_network":     ppi,
    }

    print(f"\n[OmicsFetcher] ✅ Complete:")
    print(f"  Genomics:        {len(genomics)} genes")
    print(f"  Transcriptomics: {len(transcriptomics)} genes")
    print(f"  Proteomics:      {len(proteomics)} proteins")
    print(f"  PPI:             {len(ppi['interactions'])} interactions")

    return state


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Omics Fetcher Agent Test ===\n")

    # Simulate state as LangGraph would pass it
    test_state = {
        "disease_ids": {
            "canonical_name": "Alzheimer disease",
            "opentargets_id": "MONDO_0004975",
            "mesh_id":        "D000544",
            "data_richness":  "HIGH",
        },
        "data_richness": "HIGH",
        "errors":   [],
        "warnings": [],
    }

    result = run_omics_fetcher(test_state)
    omics  = result.get("raw_omics", {})

    print("\n── Genomics top 5 ──")
    for g in omics.get("genomics", [])[:5]:
        print(f"  {g['gene_symbol']:10} score={g['score']:.3f}")

    print("\n── Transcriptomics top 5 ──")
    for t in omics.get("transcriptomics", [])[:5]:
        print(f"  {t['gene_symbol']:10} expr={t['expression_score']:.3f}")

    print("\n── Proteomics top 5 ──")
    for gene, p in list(omics.get("proteomics", {}).items())[:5]:
        if p.get("found"):
            print(f"  {gene:10} druggable={p['druggable']} structure={p['has_structure']}")

    print("\n── PPI top 5 ──")
    for ix in omics.get("ppi_network", {}).get("interactions", [])[:5]:
        print(f"  {ix['gene_a']:10} <-> {ix['gene_b']:10} score={ix['score']:.3f}")

    print("\n── KEGG Pathways ──")
    for p in omics.get("ppi_network", {}).get("enrichment", {}).get("KEGG", [])[:3]:
        print(f"  {p['term'][:50]}  fdr={p['pvalue']:.2e}")