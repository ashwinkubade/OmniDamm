# ============================================================
# OmniDamm — Signature Builder Agent
# Agent 2: Integrates all omics layers into a unified
# disease signature with ranked, classified targets
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.scoring        import compute_target_score, compute_druggability_score
from core.knowledge_graph import build_graph, get_graph_stats, visualize_graph
from config import PIPELINE


def integrate_omics(raw_omics: dict) -> dict:
    """
    Integrate all omics layers into a ranked target list.

    For each gene seen across any omics layer:
    - Compute weighted omics score
    - Classify druggability
    - Rank by combined score

    Returns:
        {
            "APOE": {
                "omics_score":        0.847,
                "genomics_score":     0.770,
                "transcriptomics_score": 0.017,
                "proteomics_score":   1.0,
                "druggability_score": 1.0,
            },
            ...
        }
    """
    genomics        = raw_omics.get("genomics", [])
    transcriptomics = raw_omics.get("transcriptomics", [])
    proteomics      = raw_omics.get("proteomics", {})

    # Collect all unique genes across all layers
    all_genes = set()
    for g in genomics:
        all_genes.add(g["gene_symbol"])
    for t in transcriptomics:
        all_genes.add(t["gene_symbol"])
    for gene in proteomics:
        all_genes.add(gene)

    scores = {}
    for gene in all_genes:
        omics_score       = compute_target_score(gene, genomics, transcriptomics, proteomics)
        druggability      = compute_druggability_score(gene, proteomics)

        # Individual layer scores for explainability
        g_score = next((g["score"] for g in genomics if g["gene_symbol"] == gene), 0.0)
        t_score = next((t["expression_score"] for t in transcriptomics
                        if t["gene_symbol"] == gene), 0.0)
        p = proteomics.get(gene, {})
        p_score = druggability if p.get("found") else 0.0

        scores[gene] = {
            "omics_score":              round(omics_score, 4),
            "genomics_score":           round(float(g_score), 4),
            "transcriptomics_score":    round(float(t_score), 4),
            "proteomics_score":         round(p_score, 4),
            "druggability_score":       round(druggability, 4),
        }

    return scores


def classify_targets(integrated_scores: dict, proteomics: dict,
                     dgidb_data: dict = None) -> tuple:
    """
    Classify each target as drugged or undrugged.

    Drugged   = has known drugs in DGIdb + decent druggability
    Undrugged = high omics score but no known drugs → needs de novo design

    Returns:
        (drugged_targets, undrugged_targets) — both lists of gene symbols
    """
    drugged   = []
    undrugged = []

    for gene, scores in integrated_scores.items():
        omics_score  = scores["omics_score"]
        drug_score   = scores["druggability_score"]

        # Skip very low-scoring targets
        if omics_score < 0.1:
            continue

        # Check if DGIdb has known drugs for this gene
        has_known_drugs = False
        if dgidb_data and gene in dgidb_data:
            has_known_drugs = len(dgidb_data[gene]) > 0

        # Also check proteomics druggability keywords
        p = proteomics.get(gene, {})
        druggable_by_protein = p.get("druggable", False)

        if has_known_drugs or druggable_by_protein:
            drugged.append(gene)
        elif omics_score >= 0.3:
            # High confidence target but no known drugs → discovery candidate
            undrugged.append(gene)

    return drugged, undrugged


def extract_pathways(raw_omics: dict) -> list:
    """
    Extract top biological pathways from enrichment data.

    Returns:
        [
            {
                "name":   "Alzheimer disease",
                "source": "KEGG",
                "fdr":    2.59e-14,
                "genes":  ["APP", "PSEN1", "APOE"],
            },
            ...
        ]
    """
    enrichment = raw_omics.get("ppi_network", {}).get("enrichment", {})
    pathways   = []

    for source, entries in enrichment.items():
        for entry in entries[:5]:
            pathways.append({
                "name":   entry.get("term", ""),
                "source": source,
                "fdr":    entry.get("pvalue", 1.0),
                "genes":  entry.get("genes", [])[:10],
                "count":  entry.get("count", 0),
            })

    # Sort by FDR (most significant first)
    pathways.sort(key=lambda x: x["fdr"])
    return pathways[:15]


def run_signature_builder(state: dict) -> dict:
    """
    Master agent function called by LangGraph.

    State in:
        state["raw_omics"]:   all omics layers
        state["disease_ids"]: resolved disease info

    State out:
        state["disease_signature"]: unified ranked targets
        state["knowledge_graph"]:   initial NetworkX graph
    """
    print("\n" + "="*55)
    print("  AGENT 2: SIGNATURE BUILDER")
    print("="*55)

    raw_omics   = state.get("raw_omics", {})
    disease_ids = state.get("disease_ids", {})
    disease_name = disease_ids.get("canonical_name", "Unknown Disease")

    if not raw_omics:
        state["errors"].append("SignatureBuilder: No raw_omics in state")
        return state

    # ── Step 1: Integrate omics layers ──
    print("[SignatureBuilder] Integrating omics layers...")
    integrated = integrate_omics(raw_omics)

    # ── Step 2: Rank targets by omics score ──
    ranked = sorted(integrated.items(),
                    key=lambda x: x[1]["omics_score"], reverse=True)

    max_targets  = PIPELINE["max_targets"]
    top_targets  = [gene for gene, _ in ranked[:max_targets]]
    target_scores = {gene: scores["omics_score"]
                     for gene, scores in ranked[:max_targets]}

    print(f"[SignatureBuilder] Top {len(top_targets)} targets identified")

    # ── Step 3: Classify drugged vs undrugged ──
    print("[SignatureBuilder] Classifying targets...")
    proteomics = raw_omics.get("proteomics", {})
    drugged, undrugged = classify_targets(integrated, proteomics)

    # Cap undrugged targets (we only design for top N)
    max_undrugged = PIPELINE["max_novel_targets"]
    undrugged_targets = [g for g in top_targets if g in undrugged][:max_undrugged]
    drugged_targets   = [g for g in top_targets if g in drugged]

    print(f"[SignatureBuilder] Drugged: {len(drugged_targets)} | "
          f"Undrugged: {len(undrugged_targets)}")

    # ── Step 4: Extract pathways ──
    print("[SignatureBuilder] Extracting pathways...")
    pathways = extract_pathways(raw_omics)

    # ── Step 5: Build knowledge graph ──
    print("[SignatureBuilder] Building knowledge graph...")
    signature = {
        "top_targets":        top_targets,
        "target_scores":      target_scores,
        "target_details":     dict(ranked[:max_targets]),
        "drugged_targets":    drugged_targets,
        "undrugged_targets":  undrugged_targets,
        "top_pathways":       pathways,
        "disease_name":       disease_name,
    }

    G = build_graph(disease_name, signature, raw_omics)
    stats = get_graph_stats(G)
    print(f"[SignatureBuilder] Graph: {stats['total_nodes']} nodes, "
          f"{stats['total_edges']} edges")

    # Save graph visualization
    viz_path = visualize_graph(G, disease_name)

    state["disease_signature"] = signature
    state["knowledge_graph"]   = G
    state["report_paths"]["graph_html"] = viz_path

    print(f"\n[SignatureBuilder] ✅ Complete:")
    print(f"  Top targets:    {top_targets[:5]}")
    print(f"  Drugged:        {drugged_targets[:5]}")
    print(f"  Undrugged:      {undrugged_targets}")
    print(f"  Top pathway:    {pathways[0]['name'] if pathways else 'None'}")

    return state


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Signature Builder Agent Test ===\n")

    # Simulate state after omics fetcher ran
    # Using realistic Alzheimer's data
    mock_state = {
        "disease_ids": {
            "canonical_name": "Alzheimer disease",
            "opentargets_id": "MONDO_0004975",
        },
        "data_richness": "HIGH",
        "raw_omics": {
            "genomics": [
                {"gene_symbol": "APP",   "score": 0.872},
                {"gene_symbol": "PSEN1", "score": 0.867},
                {"gene_symbol": "PSEN2", "score": 0.818},
                {"gene_symbol": "APOE",  "score": 0.770},
                {"gene_symbol": "GRIN1", "score": 0.704},
                {"gene_symbol": "SORL1", "score": 0.650},
                {"gene_symbol": "CDK5",  "score": 0.600},
                {"gene_symbol": "ADAM10","score": 0.580},
                {"gene_symbol": "ACHE",  "score": 0.560},
                {"gene_symbol": "BIN1",  "score": 0.520},
            ],
            "transcriptomics": [
                {"gene_symbol": "APP",   "expression_score": 0.000},
                {"gene_symbol": "PSEN1", "expression_score": 0.050},
                {"gene_symbol": "APOE",  "expression_score": 0.017},
                {"gene_symbol": "GRIN1", "expression_score": 0.000},
                {"gene_symbol": "ACHE",  "expression_score": 0.320},
            ],
            "proteomics": {
                "APP":    {"found": True, "druggable": True, "has_structure": True,
                           "function": "Amyloid precursor", "pathways": ["amyloid"]},
                "PSEN1":  {"found": True, "druggable": True, "has_structure": True,
                           "function": "Presenilin",        "pathways": ["amyloid"]},
                "APOE":   {"found": True, "druggable": True, "has_structure": True,
                           "function": "Lipoprotein",       "pathways": ["lipid"]},
                "GRIN1":  {"found": True, "druggable": True, "has_structure": True,
                           "function": "Glutamate receptor","pathways": ["signaling"]},
                "BIN1":   {"found": True, "druggable": False, "has_structure": False,
                           "function": "Myc box-dependent", "pathways": []},
                "ACHE":   {"found": True, "druggable": True, "has_structure": True,
                           "function": "Acetylcholinesterase","pathways": ["cholinergic"]},
                "CDK5":   {"found": True, "druggable": True, "has_structure": True,
                           "function": "Kinase",            "pathways": ["tau"]},
                "ADAM10": {"found": True, "druggable": True, "has_structure": True,
                           "function": "Metalloprotease",   "pathways": ["amyloid"]},
                "SORL1":  {"found": True, "druggable": False, "has_structure": False,
                           "function": "Sortilin receptor", "pathways": []},
            },
            "ppi_network": {
                "interactions": [
                    {"gene_a": "APOE",  "gene_b": "APP",   "score": 0.999},
                    {"gene_a": "APP",   "gene_b": "PSEN1", "score": 0.999},
                    {"gene_a": "APP",   "gene_b": "SORL1", "score": 0.999},
                    {"gene_a": "GRIN1", "gene_b": "CDK5",  "score": 0.850},
                ],
                "enrichment": {
                    "KEGG": [
                        {"term": "Alzheimer disease",   "pvalue": 2.59e-14,
                         "genes": ["APP", "PSEN1", "APOE", "CDK5"], "count": 4},
                        {"term": "Cholinergic synapse", "pvalue": 1.20e-8,
                         "genes": ["ACHE", "GRIN1"], "count": 2},
                    ],
                    "GO_Process": [
                        {"term": "amyloid-beta formation", "pvalue": 1.5e-10,
                         "genes": ["APP", "PSEN1"], "count": 2},
                    ]
                }
            },
        },
        "report_paths": {},
        "errors":   [],
        "warnings": [],
    }

    result = run_signature_builder(mock_state)
    sig    = result.get("disease_signature", {})

    print("\n── Top 5 targets by omics score ──")
    for gene in sig.get("top_targets", [])[:5]:
        score   = sig["target_scores"].get(gene, 0)
        details = sig["target_details"].get(gene, {})
        print(f"  {gene:10} omics={score:.3f}  "
              f"genomics={details.get('genomics_score', 0):.3f}  "
              f"druggability={details.get('druggability_score', 0):.3f}")

    print(f"\n── Drugged targets ──")
    print(f"  {sig.get('drugged_targets', [])}")

    print(f"\n── Undrugged targets (→ drug discovery) ──")
    print(f"  {sig.get('undrugged_targets', [])}")

    print(f"\n── Top pathways ──")
    for p in sig.get("top_pathways", [])[:3]:
        print(f"  {p['name']:35} fdr={p['fdr']:.2e}")