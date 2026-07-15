# ============================================================
# OmniDamm — Disease Resolver
# Maps ANY disease name/synonym to standard IDs
# Assesses data richness for pipeline mode selection
# ============================================================

import requests
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apis.opentargets import search_disease, get_disease_targets

ENTREZ_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def resolve_disease(user_input: str) -> dict:
    """
    Master function: takes any disease name and returns
    a unified disease object with all standard IDs.

    Args:
        user_input: Any disease name e.g.
                    "Alzheimer's", "ALS", "Lou Gehrig's disease",
                    "T2DM", "type 2 diabetes", "Parkinson"

    Returns:
        {
            "canonical_name":    "Alzheimer Disease",
            "user_input":        "Alzheimer's",
            "opentargets_id":    "EFO_0000249",
            "mesh_id":           "D000544",
            "synonyms":          ["AD", "Senile dementia", ...],
            "description":       "A neurodegenerative disease...",
            "gene_count":        87,
            "data_richness":     "HIGH",   # HIGH / MEDIUM / LOW
            "resolved":          True,
        }
    """
    print(f"[Resolver] Resolving: '{user_input}'")

    # Step 1: Search OpenTargets for EFO ID
    ot_results = search_disease(user_input)

    if not ot_results:
        # Try with common synonym expansions
        expanded = _expand_synonym(user_input)
        ot_results = search_disease(expanded)

    if not ot_results:
        print(f"[Resolver] Could not resolve '{user_input}' — using normalized fallback")
        return _fallback_resolve(user_input)

    best = ot_results[0]
    efo_id       = best["id"]
    canonical    = best["name"]
    description  = best.get("description", "")

    # Step 2: Get gene count to assess data richness
    print(f"[Resolver] Found: {canonical} ({efo_id})")
    targets     = get_disease_targets(efo_id, max_targets=100)
    gene_count  = len(targets)
    richness    = _assess_richness(gene_count)

    # Step 3: Get MeSH ID from NCBI
    mesh_id     = _get_mesh_id(canonical)

    # Step 4: Collect synonyms from other results
    synonyms = list({r["name"] for r in ot_results[1:6] if r["name"] != canonical})

    result = {
        "canonical_name":  canonical,
        "user_input":      user_input,
        "opentargets_id":  efo_id,
        "mesh_id":         mesh_id,
        "synonyms":        synonyms,
        "description":     description,
        "gene_count":      gene_count,
        "data_richness":   richness,
        "resolved":        True,
        "all_results":     ot_results[:5],
    }

    print(f"[Resolver] ✅ {canonical} | genes={gene_count} | richness={richness}")
    return result


def _expand_synonym(name: str) -> str:
    """
    Expand common abbreviations and synonyms.
    """
    synonyms = {
        "ad":        "Alzheimer disease",
        "pd":        "Parkinson disease",
        "als":       "Amyotrophic lateral sclerosis",
        "ms":        "Multiple sclerosis",
        "t2d":       "Type 2 diabetes",
        "t2dm":      "Type 2 diabetes mellitus",
        "t1d":       "Type 1 diabetes",
        "ra":        "Rheumatoid arthritis",
        "sle":       "Systemic lupus erythematosus",
        "ibd":       "Inflammatory bowel disease",
        "copd":      "Chronic obstructive pulmonary disease",
        "chd":       "Coronary heart disease",
        "cad":       "Coronary artery disease",
        "hf":        "Heart failure",
        "hiv":       "HIV infection",
        "tb":        "Tuberculosis",
        "nash":      "Non-alcoholic steatohepatitis",
        "nafld":     "Non-alcoholic fatty liver disease",
        "aml":       "Acute myeloid leukemia",
        "cll":       "Chronic lymphocytic leukemia",
        "nsclc":     "Non-small cell lung cancer",
        "pdac":      "Pancreatic ductal adenocarcinoma",
    }
    return synonyms.get(name.lower().strip(), name)


def _assess_richness(gene_count: int) -> str:
    """
    Classify data richness based on number of associated genes.
    This determines pipeline behavior downstream.

    HIGH   (>20 genes):  Full pipeline — all agents run normally
    MEDIUM (5-20 genes): Partial data — RAG weighted higher
    LOW    (<5 genes):   Rare disease — drug discovery prioritized
    """
    if gene_count >= 20:
        return "HIGH"
    elif gene_count >= 5:
        return "MEDIUM"
    else:
        return "LOW"


def _get_mesh_id(disease_name: str) -> str:
    """Fetch MeSH ID from NCBI for a disease name."""
    try:
        url = f"{ENTREZ_URL}/esearch.fcgi"
        params = {
            "db":      "mesh",
            "term":    f"{disease_name}[MeSH Terms]",
            "retmode": "json",
            "retmax":  1,
        }
        resp = requests.get(url, params=params, timeout=10)
        ids  = resp.json().get("esearchresult", {}).get("idlist", [])
        return f"D{ids[0]}" if ids else ""
    except Exception:
        return ""


def _fallback_resolve(user_input: str) -> dict:
    """
    Last resort when all APIs fail.
    Returns a minimal object so pipeline can still attempt to run.
    """
    return {
        "canonical_name":  user_input,
        "user_input":      user_input,
        "opentargets_id":  "",
        "mesh_id":         "",
        "synonyms":        [],
        "description":     "",
        "gene_count":      0,
        "data_richness":   "LOW",
        "resolved":        False,
    }


def normalize_disease_name(name: str) -> str:
    """
    Quick utility: normalize a disease name to lowercase standard form.
    Used for caching and deduplication.
    """
    return name.lower().strip().replace("'s", "").replace("-", " ")


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Disease Resolver Test ===\n")

    test_diseases = [
        "Alzheimer's disease",
        "ALS",
        "Type 2 diabetes",
        "Tuberculosis",
        "Parkinson disease",
    ]

    for disease in test_diseases:
        print(f"\n{'─'*50}")
        result = resolve_disease(disease)
        print(f"  Input:      {result['user_input']}")
        print(f"  Canonical:  {result['canonical_name']}")
        print(f"  OT ID:      {result['opentargets_id']}")
        print(f"  MeSH ID:    {result['mesh_id']}")
        print(f"  Genes:      {result['gene_count']}")
        print(f"  Richness:   {result['data_richness']}")
        print(f"  Resolved:   {result['resolved']}")