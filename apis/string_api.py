# ============================================================
# OmniDamm — STRING API Client
# Fetches protein-protein interaction (PPI) networks
# Docs: https://string-db.org/help/api/
# No API key needed
# ============================================================

import requests
from config import API_LIMITS

BASE_URL = "https://string-db.org/api"
SPECIES = 9606  # Homo sapiens


def get_ppi_network(gene_list: list, min_score: int = None) -> list:
    """
    Fetch protein-protein interactions for a list of genes.

    Args:
        gene_list:  e.g. ["APOE", "APP", "PSEN1"]
        min_score:  Interaction confidence threshold (0-1000)

    Returns:
        [
            {
                "gene_a": "APOE",
                "gene_b": "APP",
                "score": 0.921,
                "interaction_type": "coexpression"
            },
            ...
        ]
    """
    if min_score is None:
        min_score = API_LIMITS["string_min_score"]

    if not gene_list:
        return []

    url = f"{BASE_URL}/json/network"
    params = {
        "identifiers":      "%0d".join(gene_list),
        "species":          SPECIES,
        "required_score":   min_score,
        "caller_identity":  "omnidamm_pipeline",
    }

    try:
        resp = requests.post(url, data=params, timeout=20)
        resp.raise_for_status()
        interactions = resp.json()

        results = []
        seen = set()

        for ix in interactions:
            gene_a = ix.get("preferredName_A", "")
            gene_b = ix.get("preferredName_B", "")
            score  = float(ix.get("score", 0))

            # Deduplicate (A-B same as B-A)
            pair = tuple(sorted([gene_a, gene_b]))
            if pair in seen or gene_a == gene_b:
                continue
            seen.add(pair)

            results.append({
                "gene_a": gene_a,
                "gene_b": gene_b,
                "score":  score,
                "nscore": float(ix.get("nscore", 0)),   # Neighborhood score
                "fscore": float(ix.get("fscore", 0)),   # Gene fusion score
                "cscore": float(ix.get("cscore", 0)),   # Co-occurrence score
                "escore": float(ix.get("escore", 0)),   # Experimental score
                "tscore": float(ix.get("tscore", 0)),   # Textmining score
            })

        # Sort by score
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    except Exception as e:
        print(f"[STRING] Error fetching PPI network: {e}")
        return []


def get_interaction_partners(gene_symbol: str, limit: int = 10, min_score: int = 700) -> list:
    """
    Fetch top interaction partners for a single gene.

    Returns:
        [{"partner": "APP", "score": 0.921}, ...]
    """
    url = f"{BASE_URL}/json/interaction_partners"
    params = {
        "identifier":       gene_symbol,
        "species":          SPECIES,
        "limit":            limit,
        "required_score":   min_score,
        "caller_identity":  "omnidamm_pipeline",
    }

    try:
        resp = requests.post(url, data=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        partners = []
        for item in data:
            partner = item.get("preferredName_B", "")
            if partner and partner != gene_symbol:
                partners.append({
                    "partner": partner,
                    "score":   float(item.get("score", 0)),
                    "escore":  float(item.get("escore", 0)),
                })

        return sorted(partners, key=lambda x: x["score"], reverse=True)

    except Exception as e:
        print(f"[STRING] Error fetching partners for {gene_symbol}: {e}")
        return []


def get_functional_enrichment(gene_list: list) -> dict:
    """
    Fetch pathway/GO enrichment for a list of genes.
    Useful for understanding biological context.

    Returns:
        {
            "KEGG": [{"pathway": "Alzheimer disease", "pvalue": 1e-8, "genes": [...]}],
            "GO_Process": [...],
            "GO_Function": [...],
        }
    """
    if not gene_list:
        return {}

    url = f"{BASE_URL}/json/enrichment"
    params = {
        "identifiers":     "%0d".join(gene_list),
        "species":         SPECIES,
        "caller_identity": "omnidamm_pipeline",
    }

    try:
        resp = requests.post(url, data=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        results = {"KEGG": [], "GO_Process": [], "GO_Function": [], "Reactome": []}

        for item in data:
            category = item.get("category", "")
            # inputGenes can be a list or comma-separated string
            raw_genes = item.get("inputGenes", [])
            if isinstance(raw_genes, str):
                genes = [g.strip() for g in raw_genes.split(",") if g.strip()]
            else:
                genes = raw_genes if isinstance(raw_genes, list) else []

            entry = {
                "term":     item.get("description", ""),
                "term_id":  item.get("term", ""),
                "pvalue":   float(item.get("fdr", 1.0)),
                "genes":    genes,
                "count":    int(item.get("number_of_genes", 0)),
            }

            if category == "KEGG":
                results["KEGG"].append(entry)
            elif category == "Process":
                results["GO_Process"].append(entry)
            elif category == "Function":
                results["GO_Function"].append(entry)
            elif category == "RCTM":
                results["Reactome"].append(entry)

        # Sort each by p-value
        for k in results:
            results[k].sort(key=lambda x: x["pvalue"])
            results[k] = results[k][:10]  # Top 10 per category

        return results

    except Exception as e:
        print(f"[STRING] Error fetching enrichment: {e}")
        return {}


# ---- Quick test ----
if __name__ == "__main__":
    print("=== STRING API Test ===\n")

    test_genes = ["APOE", "APP", "PSEN1", "MAPT", "BIN1"]

    print(f"[1] Fetching PPI network for {test_genes}...")
    ppi = get_ppi_network(test_genes)
    print(f"  Found {len(ppi)} interactions")
    for ix in ppi[:5]:
        print(f"  {ix['gene_a']:10} <-> {ix['gene_b']:10} score={ix['score']:.3f}")

    print(f"\n[2] Fetching partners for APOE...")
    partners = get_interaction_partners("APOE", limit=5)
    for p in partners:
        print(f"  {p['partner']:10} score={p['score']:.3f}")

    print(f"\n[3] Fetching pathway enrichment...")
    enrichment = get_functional_enrichment(test_genes)
    print(f"  KEGG pathways: {len(enrichment.get('KEGG', []))}")
    for pathway in enrichment.get("KEGG", [])[:3]:
        print(f"  {pathway['term'][:50]}  fdr={pathway['pvalue']:.2e}")