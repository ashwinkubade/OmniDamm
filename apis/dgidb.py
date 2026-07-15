# ============================================================
# OmniDamm — DGIdb API Client
# DGIdb v5 uses GraphQL now (not REST)
# Docs: https://dgidb.org/api
# ============================================================

import requests

GRAPHQL_URL = "https://dgidb.org/api/graphql"


def _query(query: str, variables: dict = {}) -> dict:
    """Execute a GraphQL query against DGIdb."""
    try:
        resp = requests.post(
            GRAPHQL_URL,
            json={"query": query, "variables": variables},
            headers={"Content-Type": "application/json"},
            timeout=20,
        )
        resp.raise_for_status()

        result = resp.json()

        if "errors" in result:
            print("\n===== DGIdb GraphQL Errors =====")
            for err in result["errors"]:
                print(err["message"])
            print("================================\n")

        return result.get("data", {})

    except Exception as e:
        print(f"[DGIdb] GraphQL error: {e}")
        return {}


def get_drugs_for_gene(gene_symbol: str) -> list:
    """
    Fetch all drugs that interact with a gene.

    Returns:
        [{"drug_name": "METFORMIN", "interaction_types": ["inhibitor"], ...}]
    """
    query = """
    query GetDrugInteractions($gene: String!) {
        genes(names: [$gene]) {
            nodes {
                name
                interactions {
                    drug {
                        name
                        conceptId
                        approved
                    }
                    interactionTypes {
                        type
                        directionality
                    }
                    sources {
                        fullName
                    }
                    
                }
            }
        }
    }
    """
    data = _query(query, {"gene": gene_symbol})
    nodes = data.get("genes", {}).get("nodes", [])

    results = []
    for node in nodes:
        for ix in node.get("interactions", []):
            drug = ix.get("drug", {})
            drug_name = drug.get("name", "")
            if not drug_name:
                continue

            interaction_types = [
                t.get("type", "") for t in ix.get("interactionTypes", [])
            ]
            sources = [s.get("fullName", "") for s in ix.get("sources", [])]

            results.append({
                "drug_name":         drug_name.upper(),
                "drug_concept_id":   drug.get("conceptId", ""),
                "gene_symbol":       gene_symbol,
                "approved":          drug.get("approved", False),
                "interaction_types": interaction_types,
                "sources":           sources,
                "pmids":             ix.get("pmids", []),
                "score":             float(ix.get("score", 0) or 0),
            })

    return results


def get_drugs_for_genes(gene_list: list) -> dict:
    """
    Batch fetch drugs for multiple genes in one GraphQL call.

    Returns:
        {"APOE": [...drugs...], "MTOR": [...drugs...], ...}
    """
    if not gene_list:
        return {}

    query = """
    query GetDrugInteractionsBatch($genes: [String!]!) {
        genes(names: $genes) {
            nodes {
                name
                interactions {
                    drug {
                        name
                        conceptId
                        approved
                    }
                    interactionTypes {
                        type
                        directionality
                    }
                    sources {
                        fullName
                    }
                    
                }
            }
        }
    }
    """
    data = _query(query, {"genes": gene_list})
    nodes = data.get("genes", {}).get("nodes", [])

    results = {gene.upper(): [] for gene in gene_list}

    for node in nodes:
        gene = node.get("name", "").upper()
        if gene not in results:
            continue

        for ix in node.get("interactions", []):
            drug = ix.get("drug", {})
            drug_name = drug.get("name", "")
            if not drug_name:
                continue

            interaction_types = [
                t.get("type", "") for t in ix.get("interactionTypes", [])
            ]
            sources = [s.get("fullName", "") for s in ix.get("sources", [])]

            results[gene].append({
                "drug_name":         drug_name.upper(),
                "drug_concept_id":   drug.get("conceptId", ""),
                "gene_symbol":       gene,
                "approved":          drug.get("approved", False),
                "interaction_types": interaction_types,
                "sources":           sources,
    
            })

    return results


def get_gene_categories(gene_list: list) -> dict:
    """
    Get druggability categories for genes.

    Returns:
        {"EGFR": ["KINASE", "DRUGGABLE GENOME"], "BIN1": [], ...}
    """
    if not gene_list:
        return {}

    query = """
    query GetGeneCategories($genes: [String!]!) {
        genes(names: $genes) {
            nodes {
                name
                geneCategoriesWithSources {
                    name
                }
            }
        }
    }
    """
    data = _query(query, {"genes": gene_list})
    nodes = data.get("genes", {}).get("nodes", [])

    results = {gene.upper(): [] for gene in gene_list}

    for node in nodes:
        gene = node.get("name", "").upper()
        categories = [
            c.get("name", "") for c in node.get("geneCategoriesWithSources", [])
        ]
        if gene in results:
            results[gene] = categories

    return results


# ---- Quick test ----
if __name__ == "__main__":
    print("=== DGIdb API Test (GraphQL v5) ===\n")

    test_genes = ["APOE", "MTOR", "EGFR"]

    print(f"[1] Fetching drugs for {test_genes}...")
    drug_map = get_drugs_for_genes(test_genes)
    for gene, drugs in drug_map.items():
        print(f"\n  {gene}: {len(drugs)} drugs")
        for d in drugs[:3]:
            print(f"    {d['drug_name']:25} approved={d['approved']} types={d['interaction_types']}")

    print("\n[2] Gene categories...")
    cats = get_gene_categories(test_genes)
    for gene, c in cats.items():
        print(f"  {gene}: {c}")