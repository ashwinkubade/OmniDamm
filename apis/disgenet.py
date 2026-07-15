# ============================================================
# OmniDamm — DisGeNET API Client
# Uses DisGeNET REST API v1
# Free tier works without key for basic queries
# Docs: https://www.disgenet.org/api/
# ============================================================

import requests
import time

BASE_URL = "https://www.disgenet.org/api"


def _get_headers(api_key: str = "") -> dict:
    headers = {"accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def search_disease_by_name(disease_name: str, api_key: str = "") -> list:
    """
    Search DisGeNET for diseases matching a name.
    Falls back to NCBI search if DisGeNET fails.

    Returns:
        [{"disease_id": "umls:C0002395", "disease_name": "Alzheimer Disease"}, ...]
    """
    # Try DisGeNET first
    url = f"{BASE_URL}/disease/search"
    params = {"q": disease_name, "limit": 10}

    try:
        resp = requests.get(url, headers=_get_headers(api_key), params=params, timeout=15)
        if resp.status_code == 200 and resp.text.strip():
            data = resp.json()
            if isinstance(data, list) and data:
                return [
                    {
                        "disease_id":   f"umls:{item.get('diseaseId', '')}",
                        "disease_name": item.get("diseaseName", ""),
                        "type":         item.get("type", "disease"),
                    }
                    for item in data
                ]
    except Exception as e:
        print(f"[DisGeNET] Search error: {e}")

    # Fallback: use NCBI MeSH via Entrez
    return _search_via_ncbi(disease_name)


def _search_via_ncbi(disease_name: str) -> list:
    """
    Fallback disease search using NCBI MeSH.
    Returns DisGeNET-compatible format.
    """
    try:
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
        params = {
            "db":      "mesh",
            "term":    f"{disease_name}[MeSH Terms]",
            "retmode": "json",
            "retmax":  5,
        }
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        ids = resp.json().get("esearchresult", {}).get("idlist", [])

        if not ids:
            # Try broader search
            params["term"] = disease_name
            resp = requests.get(url, params=params, timeout=15)
            ids = resp.json().get("esearchresult", {}).get("idlist", [])

        if ids:
            # Return a usable result even without UMLS ID
            return [{
                "disease_id":   f"mesh:{ids[0]}",
                "disease_name": disease_name,
                "type":         "disease",
                "source":       "ncbi_mesh"
            }]

    except Exception as e:
        print(f"[DisGeNET] NCBI fallback error: {e}")

    # Last resort: return normalized name so pipeline can continue
    return [{
        "disease_id":   f"name:{disease_name.lower().replace(' ', '_')}",
        "disease_name": disease_name,
        "type":         "disease",
        "source":       "normalized"
    }]


def get_disease_genes(
    disease_id: str,
    disease_name: str = "",
    api_key: str = "",
    min_score: float = 0.3
) -> list:
    """
    Fetch genes associated with a disease from DisGeNET.
    Falls back to OpenTargets if DisGeNET fails.

    Args:
        disease_id: UMLS/MeSH/Name identifier
        disease_name: Human-readable disease name (used for fallback)
        api_key: DisGeNET API key
        min_score: Minimum association score

    Returns:
        [{"gene_symbol": "APOE", "score": 0.91, "pmid_count": 234}, ...]
    """

    # Strip prefix
    cui = (
        disease_id.replace("umls:", "")
        .replace("C:", "")
        .replace("mesh:", "")
        .replace("name:", "")
    )

    # Try DisGeNET
    url = f"{BASE_URL}/gda/disease/{cui}"
    params = {
        "source": "ALL",
        "format": "json",
        "limit": 50,
        "min_score": min_score,
    }

    try:
        resp = requests.get(
            url,
            headers=_get_headers(api_key),
            params=params,
            timeout=15,
        )

        if resp.status_code == 200 and resp.text.strip():
            data = resp.json()

            if isinstance(data, list) and data:
                results = [
                    {
                        "gene_symbol": item.get("gene_symbol", ""),
                        "gene_id": item.get("geneid", 0),
                        "score": float(item.get("score", 0)),
                        "ei": float(item.get("ei", 0)),
                        "pmid_count": int(item.get("pmid_count", 0)),
                        "disease_name": item.get("disease_name", ""),
                    }
                    for item in data
                    if item.get("gene_symbol")
                ]

                results.sort(key=lambda x: x["score"], reverse=True)

                if results:
                    return results

    except Exception as e:
        print(f"[DisGeNET] Gene fetch error: {e}")

    # Fallback: OpenTargets
    print("[DisGeNET] Falling back to OpenTargets for gene fetch...")

    fallback_name = disease_name if disease_name else disease_id

    return _get_genes_via_opentargets(fallback_name)


def _get_genes_via_opentargets(disease_id: str) -> list:
    """
    Fallback: fetch disease genes via OpenTargets GraphQL.
    Returns DisGeNET-compatible format.
    """
    # Try to find EFO ID from disease name if we only have mesh/name ID
    from apis.opentargets import search_disease, get_disease_targets

    try:
        # Extract searchable name from ID
        disease_name = disease_id.replace("name:", "").replace("_", " ").replace("mesh:", "")

        diseases = search_disease(disease_name)
        if not diseases:
            return []

        efo_id  = diseases[0]["id"]
        targets = get_disease_targets(efo_id, max_targets=50)

        return [
            {
                "gene_symbol": t["gene_symbol"],
                "gene_id":     0,
                "score":       float(t["overall_score"]),
                "ei":          float(t["genetic_score"]),
                "pmid_count":  0,
                "disease_name": diseases[0]["name"],
                "source":      "opentargets_fallback",
            }
            for t in targets if t.get("gene_symbol")
        ]

    except Exception as e:
        print(f"[DisGeNET] OpenTargets fallback error: {e}")
        return []


def get_gene_disease_associations(gene_symbol: str, api_key: str = "") -> list:
    """Reverse lookup: given a gene, find associated diseases."""
    url = f"{BASE_URL}/gda/gene/{gene_symbol}"
    params = {"format": "json", "limit": 20}
    try:
        resp = requests.get(url, headers=_get_headers(api_key), params=params, timeout=15)
        if resp.status_code == 200 and resp.text.strip():
            return resp.json()
    except Exception as e:
        print(f"[DisGeNET] Reverse lookup error for {gene_symbol}: {e}")
    return []


# ---- Quick test ----
if __name__ == "__main__":
    print("=== DisGeNET API Test ===\n")

    print("[1] Searching for 'Alzheimer'...")
    diseases = search_disease_by_name("Alzheimer")
    for d in diseases[:3]:
        print(f"  {d['disease_id']} — {d['disease_name']}")

    if diseases:
        print(f"\n[2] Fetching genes for {diseases[0]['disease_id']}...")

        genes = get_disease_genes(
            disease_id=diseases[0]["disease_id"],
            disease_name=diseases[0]["disease_name"]
        )

        print(f"  Found {len(genes)} genes")

        for g in genes[:5]:
            print(f"  {g['gene_symbol']:10} score={g['score']:.3f}")