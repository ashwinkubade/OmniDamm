# ============================================================
# OmniDamm — UniProt API Client
# Fetches protein metadata, function, pathways, druggability
# Docs: https://www.uniprot.org/help/api
# No API key needed
# ============================================================

import requests
import time

BASE_URL = "https://rest.uniprot.org"


def get_protein_by_gene(gene_symbol: str, organism: str = "human") -> dict:
    """
    Fetch UniProt protein entry for a gene symbol.

    Args:
        gene_symbol: e.g. "APOE", "APP", "PSEN1"
        organism:    "human" (maps to taxonomy 9606)

    Returns:
        {
            "uniprot_id": "P02649",
            "protein_name": "Apolipoprotein E",
            "gene_symbol": "APOE",
            "function": "Mediates the binding...",
            "pathways": ["Lipid metabolism", "Amyloid processing"],
            "go_terms": [...],
            "druggable": True,
            "has_structure": True,
            "sequence_length": 317,
            "subcellular_location": ["Extracellular", "Plasma membrane"]
        }
    """
    # Search by gene name + human organism
    search_url = f"{BASE_URL}/uniprotkb/search"
    params = {
        "query": f"gene:{gene_symbol} AND organism_id:9606 AND reviewed:true",
        "format": "json",
        "size": 1,
        # No fields param — parse from full response to avoid 400 errors
    }

    try:
        resp = requests.get(search_url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])

        if not results:
            # Fallback: try without "reviewed" filter
            params["query"] = f"gene:{gene_symbol} AND organism_id:9606"
            resp = requests.get(search_url, params=params, timeout=15)
            data = resp.json()
            results = data.get("results", [])

        if not results:
            return {"gene_symbol": gene_symbol, "found": False}

        entry = results[0]
        return _parse_protein_entry(entry, gene_symbol)

    except Exception as e:
        print(f"[UniProt] Error fetching protein for {gene_symbol}: {e}")
        return {"gene_symbol": gene_symbol, "found": False}


def _parse_protein_entry(entry: dict, gene_symbol: str) -> dict:
    """Parse a UniProt JSON entry into our standard format."""

    # Protein name
    protein_names = entry.get("proteinDescription", {})
    rec_name = protein_names.get("recommendedName", {})
    protein_name = rec_name.get("fullName", {}).get("value", gene_symbol)

    # Function text
    comments = entry.get("comments", [])
    function_text = ""
    pathways = []
    subcellular = []

    for comment in comments:
        comment_type = comment.get("commentType", "")
        if comment_type == "FUNCTION":
            texts = comment.get("texts", [])
            if texts:
                function_text = texts[0].get("value", "")
        elif comment_type == "PATHWAY":
            texts = comment.get("texts", [])
            for t in texts:
                pathways.append(t.get("value", ""))
        elif comment_type == "SUBCELLULAR LOCATION":
            locs = comment.get("subcellularLocations", [])
            for loc in locs:
                loc_name = loc.get("location", {}).get("value", "")
                if loc_name:
                    subcellular.append(loc_name)

    # GO terms
    go_terms = []
    for ref in entry.get("uniProtKBCrossReferences", []):
        if ref.get("database") == "GO":
            props = {p["key"]: p["value"] for p in ref.get("properties", [])}
            go_terms.append({
                "id": ref.get("id", ""),
                "term": props.get("GoTerm", ""),
                "aspect": props.get("GoEvidenceType", "")
            })

    # Has 3D structure?
    has_structure = any(
        ref.get("database") in ["PDB", "AlphaFoldDB"]
        for ref in entry.get("uniProtKBCrossReferences", [])
    )

    # Druggability heuristic:
    # Protein has known structure + is membrane/receptor/enzyme → likely druggable
    keywords = [kw.get("name", "") for kw in entry.get("keywords", [])]
    druggable_keywords = {
        "Receptor", "Kinase", "Protease", "Channel", "Transferase",
        "Hydrolase", "Oxidoreductase", "Transporter", "G-protein coupled receptor"
    }
    druggable = has_structure or bool(druggable_keywords & set(keywords))

    return {
        "uniprot_id":           entry.get("primaryAccession", ""),
        "gene_symbol":          gene_symbol,
        "protein_name":         protein_name,
        "function":             function_text[:500],  # Truncate for storage
        "pathways":             pathways,
        "go_terms":             go_terms[:10],
        "subcellular_location": subcellular,
        "has_structure":        has_structure,
        "druggable":            druggable,
        "keywords":             keywords,
        "sequence_length":      entry.get("sequence", {}).get("length", 0),
        "found":                True,
    }


def get_protein_by_uniprot_id(uniprot_id: str) -> dict:
    """Fetch protein entry by UniProt accession ID directly."""
    url = f"{BASE_URL}/uniprotkb/{uniprot_id}.json"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        return _parse_protein_entry(resp.json(), uniprot_id)
    except Exception as e:
        print(f"[UniProt] Error fetching {uniprot_id}: {e}")
        return {"uniprot_id": uniprot_id, "found": False}


def batch_fetch_proteins(gene_list: list) -> dict:
    """
    Fetch protein info for a list of genes.
    Returns dict keyed by gene symbol.
    Rate limited to avoid hammering UniProt.
    """
    results = {}
    for i, gene in enumerate(gene_list):
        print(f"  [UniProt] Fetching {gene} ({i+1}/{len(gene_list)})...")
        results[gene] = get_protein_by_gene(gene)
        time.sleep(0.3)  # Be polite to UniProt
    return results


# ---- Quick test ----
if __name__ == "__main__":
    print("=== UniProt API Test ===\n")

    test_genes = ["APOE", "APP", "PSEN1"]
    for gene in test_genes:
        print(f"[{gene}]")
        info = get_protein_by_gene(gene)
        if info.get("found"):
            print(f"  UniProt ID:   {info['uniprot_id']}")
            print(f"  Protein name: {info['protein_name']}")
            print(f"  Druggable:    {info['druggable']}")
            print(f"  Has structure:{info['has_structure']}")
            print(f"  Pathways:     {info['pathways'][:2]}")
        else:
            print(f"  Not found")
        print()