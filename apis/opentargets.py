# ============================================================
# OmniDamm — OpenTargets API Client
# Fetches disease-target associations with multi-omics evidence
# Docs: https://platform-docs.opentargets.org/api-overview
# Uses GraphQL — no API key needed
# ============================================================

import requests
from config import API_LIMITS

GRAPHQL_URL = "https://api.platform.opentargets.org/api/v4/graphql"


def _query(query: str, variables: dict) -> dict:
    """Execute a GraphQL query against OpenTargets platform."""
    try:
        resp = requests.post(
            GRAPHQL_URL,
            json={"query": query, "variables": variables},
            timeout=30,
            headers={"Content-Type": "application/json"}
        )
        resp.raise_for_status()
        return resp.json().get("data", {})
    except Exception as e:
        print(f"[OpenTargets] GraphQL error: {e}")
        return {}


def search_disease(disease_name: str) -> list:
    """
    Search OpenTargets for a disease by name.

    Returns:
        [{"id": "EFO_0000249", "name": "Alzheimer disease", "description": "..."}, ...]
    """
    query = """
    query SearchDisease($query: String!) {
        search(queryString: $query, entityNames: ["disease"], page: {index: 0, size: 5}) {
            hits {
                id
                name
                description
                entity
            }
        }
    }
    """
    data = _query(query, {"query": disease_name})
    hits = data.get("search", {}).get("hits", [])
    return [
        {
            "id":          h.get("id", ""),
            "name":        h.get("name", ""),
            "description": h.get("description", ""),
        }
        for h in hits if h.get("entity") == "disease"
    ]


def get_disease_targets(disease_efo_id: str, max_targets: int = 50) -> list:
    """
    Fetch top drug targets for a disease with evidence scores.

    Args:
        disease_efo_id: EFO ID e.g. "EFO_0000249"
        max_targets:    Max number of targets to return

    Returns:
        [
            {
                "target_id": "ENSG00000130203",
                "gene_symbol": "APOE",
                "target_name": "Apolipoprotein E",
                "overall_score": 0.91,
                "genetic_score": 0.87,
                "expression_score": 0.54,
                "literature_score": 0.72,
                "tractability": {...}
            },
            ...
        ]
    """
    query = """
    query DiseaseTargets($efoId: String!, $size: Int!) {
        disease(efoId: $efoId) {
            id
            name
            associatedTargets(page: {index: 0, size: $size}) {
                rows {
                    target {
                        id
                        approvedSymbol
                        approvedName
                        tractability {
                            modality
                            value
                        }
                    }
                    score
                    datatypeScores {
                        id
                        score
                    }
                }
            }
        }
    }
    """
    data = _query(query, {"efoId": disease_efo_id, "size": max_targets})
    disease_data = data.get("disease") or {}

    # MONDO IDs sometimes fail — fallback to search-based ID
    if not disease_data and disease_efo_id.startswith("MONDO_"):
        search_results = search_disease(disease_efo_id.replace("MONDO_", ""))
        if search_results:
            alt_id = search_results[0]["id"]
            data = _query(query, {"efoId": alt_id, "size": max_targets})
            disease_data = data.get("disease") or {}

    rows = (disease_data.get("associatedTargets") or {}).get("rows", [])

    results = []
    for row in rows:
        target = row.get("target", {})
        datatype_scores = {d["id"]: d["score"] for d in row.get("datatypeScores", [])}

        # Extract tractability
        tractability = {}
        for t in target.get("tractability", []):
            tractability[t.get("modality", "")] = t.get("value", False)

        results.append({
            "target_id":        target.get("id", ""),
            "gene_symbol":      target.get("approvedSymbol", ""),
            "target_name":      target.get("approvedName", ""),
            "overall_score":    float(row.get("score", 0)),
            "genetic_score":    float(datatype_scores.get("genetic_association", 0)),
            "expression_score": float(datatype_scores.get("rna_expression", 0)),
            "literature_score": float(datatype_scores.get("literature", 0)),
            "somatic_score":    float(datatype_scores.get("somatic_mutation", 0)),
            "tractability":     tractability,
        })

    results.sort(key=lambda x: x["overall_score"], reverse=True)
    return results


def get_target_expression(target_ensembl_id: str) -> dict:
    """
    Fetch RNA expression data for a gene/target.

    Returns expression levels across tissues — useful for
    transcriptomics signal.
    """
    query = """
    query TargetExpression($ensemblId: String!) {
        target(ensemblId: $ensemblId) {
            id
            approvedSymbol
            expressions {
                tissue {
                    id
                    label
                    anatomicalSystems
                }
                rna {
                    level
                    value
                    unit
                    zscore
                }
                protein {
                    level
                    reliability
                    cellType {
                        name
                        reliability
                        level
                    }
                }
            }
        }
    }
    """
    data = _query(query, {"ensemblId": target_ensembl_id})
    target = data.get("target", {})
    return {
        "gene_symbol": target.get("approvedSymbol", ""),
        "expressions": target.get("expressions", [])
    }


def get_known_drugs_for_target(target_ensembl_id: str) -> list:
    """
    Fetch known drugs that interact with a target.
    Useful for the repurposing agent.
    """
    query = """
    query TargetDrugs($ensemblId: String!) {
        target(ensemblId: $ensemblId) {
            approvedSymbol
            knownDrugs(size: 20) {
                rows {
                    drug {
                        id
                        name
                        maximumClinicalTrialPhase
                        mechanismsOfAction {
                            rows {
                                actionType
                            }
                        }
                    }
                    disease {
                        name
                    }
                    phase
                    status
                }
            }
        }
    }
    """
    data = _query(query, {"ensemblId": target_ensembl_id})
    target = data.get("target", {})
    rows = target.get("knownDrugs", {}).get("rows", [])

    results = []
    for row in rows:
        drug = row.get("drug", {})
        actions = drug.get("mechanismsOfAction", {}).get("rows", [])
        results.append({
            "drug_id":        drug.get("id", ""),
            "drug_name":      drug.get("name", ""),
            "max_phase":      drug.get("maximumClinicalTrialPhase", 0),
            "action_types":   [a.get("actionType", "") for a in actions],
            "disease_context": row.get("disease", {}).get("name", ""),
            "trial_phase":    row.get("phase", 0),
            "trial_status":   row.get("status", ""),
        })
    return results


# ---- Quick test ----
if __name__ == "__main__":
    print("=== OpenTargets API Test ===\n")

    print("[1] Searching for 'Alzheimer disease'...")
    diseases = search_disease("Alzheimer disease")
    for d in diseases[:3]:
        print(f"  {d['id']} — {d['name']}")

    if diseases:
        efo_id = diseases[0]["id"]
        print(f"\n[2] Fetching targets for {efo_id}...")
        targets = get_disease_targets(efo_id, max_targets=5)
        for t in targets:
            print(f"  {t['gene_symbol']:10} overall={t['overall_score']:.3f}  "
                  f"genetic={t['genetic_score']:.3f}  expr={t['expression_score']:.3f}")

        if targets:
            print(f"\n[3] Fetching drugs for {targets[0]['gene_symbol']}...")
            drugs = get_known_drugs_for_target(targets[0]["target_id"])
            for d in drugs[:3]:
                print(f"  {d['drug_name']:20} phase={d['max_phase']}")