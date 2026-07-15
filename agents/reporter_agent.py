# ============================================================
# OmniDamm — Reporter Agent
# Agent 7: Generates all output files
# CSV candidates + Markdown report + JSON summary
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from datetime import datetime
from config import OUTPUT_PATHS


def generate_csv(candidates: list, disease_name: str) -> str:
    """
    Generate ranked candidates CSV file.

    Returns: file path
    """
    import csv

    os.makedirs(OUTPUT_PATHS["candidates"], exist_ok=True)
    safe_name = disease_name.replace(" ", "_").lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    filepath  = f"{OUTPUT_PATHS['candidates']}{safe_name}_{timestamp}.csv"

    fields = [
        "rank", "drug_name", "candidate_type", "final_score",
        "omics_overlap", "target_confidence", "literature_score",
        "admet_score", "targets_hit", "approved", "max_phase",
        "smiles", "molecular_weight", "interaction_types",
    ]

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()

        for i, c in enumerate(candidates, 1):
            bd = c.get("score_breakdown", {})
            row = {
                "rank":              i,
                "drug_name":         c.get("drug_name", c.get("name", "")),
                "candidate_type":    c.get("candidate_type", ""),
                "final_score":       c.get("final_score", 0),
                "omics_overlap":     bd.get("omics_overlap", 0),
                "target_confidence": bd.get("target_confidence", 0),
                "literature_score":  bd.get("literature_score",
                                           c.get("literature_score", 0)),
                "admet_score":       c.get("admet_score",
                                          bd.get("admet_score", 0)),
                "targets_hit":       ", ".join(c.get("targets_hit", [])),
                "approved":          c.get("approved", False),
                "max_phase":         c.get("max_phase", 0),
                "smiles":            c.get("smiles", ""),
                "molecular_weight":  c.get("molecular_weight",
                                          c.get("mol_properties", {}).get("mw", 0)),
                "interaction_types": ", ".join(c.get("interaction_types", [])),
            }
            writer.writerow(row)

    print(f"[Reporter] CSV saved → {filepath}")
    return filepath


def generate_markdown_report(state: dict) -> str:
    """
    Generate full Markdown report with all findings.

    Returns: file path
    """
    disease_ids      = state.get("disease_ids", {})
    disease_name     = disease_ids.get("canonical_name", "Unknown Disease")
    candidates       = state.get("unified_candidates", [])
    signature        = state.get("disease_signature", {})
    evidence         = state.get("literature_evidence", {})
    raw_omics        = state.get("raw_omics", {})

    os.makedirs(OUTPUT_PATHS["reports"], exist_ok=True)
    safe_name = disease_name.replace(" ", "_").lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    filepath  = f"{OUTPUT_PATHS['reports']}{safe_name}_{timestamp}.md"

    repurposed = [c for c in candidates if c.get("candidate_type") == "repurposed"]
    novel      = [c for c in candidates if c.get("candidate_type") == "novel"]

    with open(filepath, "w", encoding="utf-8") as f:
        # Header
        f.write(f"# OmniDamm Report: {disease_name}\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        f.write(f"**Disease ID:** {disease_ids.get('opentargets_id', 'N/A')}\n\n")
        f.write(f"**Data Richness:** {state.get('data_richness', 'N/A')}\n\n")
        f.write("---\n\n")

        # Disease Summary
        f.write("## Disease Summary\n\n")
        f.write(f"- **Canonical Name:** {disease_name}\n")
        f.write(f"- **OpenTargets ID:** {disease_ids.get('opentargets_id', 'N/A')}\n")
        f.write(f"- **MeSH ID:** {disease_ids.get('mesh_id', 'N/A')}\n")
        f.write(f"- **Genes Identified:** {len(signature.get('top_targets', []))}\n")
        f.write(f"- **Drugged Targets:** {len(signature.get('drugged_targets', []))}\n")
        f.write(f"- **Undrugged Targets:** {len(signature.get('undrugged_targets', []))}\n\n")

        # Multi-omics summary
        f.write("## Multi-Omics Data Summary\n\n")
        genomics = raw_omics.get("genomics", [])
        transcriptomics = raw_omics.get("transcriptomics", [])
        proteomics = raw_omics.get("proteomics", {})
        ppi = raw_omics.get("ppi_network", {})

        f.write(f"| Layer | Count |\n|---|---|\n")
        f.write(f"| Genomics (disease genes) | {len(genomics)} |\n")
        f.write(f"| Transcriptomics (expression) | {len(transcriptomics)} |\n")
        f.write(f"| Proteomics (proteins) | {len(proteomics)} |\n")
        f.write(f"| PPI Interactions | {len(ppi.get('interactions', []))} |\n\n")

        # Top targets
        f.write("## Top Disease Targets\n\n")
        f.write("| Rank | Gene | Omics Score | Druggable |\n|---|---|---|---|\n")
        for i, gene in enumerate(signature.get("top_targets", [])[:10], 1):
            score    = signature.get("target_scores", {}).get(gene, 0)
            p        = raw_omics.get("proteomics", {}).get(gene, {})
            druggable = "✅" if p.get("druggable") else "❌"
            f.write(f"| {i} | {gene} | {score:.3f} | {druggable} |\n")
        f.write("\n")

        # Top pathways
        f.write("## Top Biological Pathways\n\n")
        f.write("| Pathway | Source | FDR |\n|---|---|---|\n")
        for p in signature.get("top_pathways", [])[:5]:
            f.write(f"| {p['name']} | {p['source']} | {p['fdr']:.2e} |\n")
        f.write("\n")

        # Drug candidates
        f.write(f"## Drug Candidates ({len(candidates)} total)\n\n")
        f.write(f"### Repurposed Drugs ({len(repurposed)})\n\n")
        f.write("| Rank | Drug | Score | Targets | Approved |\n|---|---|---|---|---|\n")
        for i, c in enumerate(repurposed[:10], 1):
            name    = c.get("drug_name", "")
            score   = c.get("final_score", 0)
            targets = ", ".join(c.get("targets_hit", [])[:3])
            approved = "✅" if c.get("approved") else "❌"
            f.write(f"| {i} | {name} | {score:.4f} | {targets} | {approved} |\n")
        f.write("\n")

        f.write(f"### Novel Molecules ({len(novel)})\n\n")
        f.write("| Rank | Name | Score | Target | ADMET | SMILES |\n"
                "|---|---|---|---|---|---|\n")
        for i, c in enumerate(novel, 1):
            name  = c.get("drug_name", c.get("name", ""))
            score = c.get("final_score", 0)
            tgt   = c.get("target_gene", "")
            admet = c.get("admet_score", 0)
            smi   = c.get("smiles", "")[:30]
            f.write(f"| {i} | {name} | {score:.4f} | {tgt} | {admet:.3f} | {smi} |\n")
        f.write("\n")

        # Top 5 rationales
        f.write("## Drug Rationales (Top 5)\n\n")
        for c in candidates[:5]:
            drug_name = c.get("drug_name", c.get("name", ""))
            ev        = evidence.get(drug_name, {})
            rationale = ev.get("rationale", c.get("literature_evidence", ""))
            papers    = ev.get("paper_count", 0)

            if not rationale:
                continue

            f.write(f"### {drug_name}\n\n")
            f.write(f"**Score:** {c.get('final_score', 0):.4f} | "
                    f"**Type:** {c.get('candidate_type', '')} | "
                    f"**Papers:** {papers}\n\n")
            f.write(f"{rationale}\n\n")
            f.write("---\n\n")

        # Methodology
        f.write("## Methodology\n\n")
        f.write("OmniDamm integrates multi-omics data from DisGeNET, OpenTargets, "
                "UniProt, and STRING to build a disease molecular signature. "
                "Drug repurposing candidates are identified via DGIdb drug-gene "
                "interactions, scored by omics overlap and literature evidence "
                "retrieved via PubMed RAG. Novel molecules for undrugged targets "
                "are generated using ChemBERTa and scored with RDKit-based ADMET "
                "descriptors.\n\n")
        f.write("*Generated by OmniDamm — Disease-Agnostic Drug Repurposing & "
                "Discovery Pipeline*\n")

    print(f"[Reporter] Markdown saved → {filepath}")
    return filepath


def generate_json(state: dict) -> str:
    """
    Generate machine-readable JSON summary.

    Returns: file path
    """
    disease_name = state.get("disease_ids", {}).get("canonical_name", "unknown")
    os.makedirs(OUTPUT_PATHS["candidates"], exist_ok=True)
    safe_name = disease_name.replace(" ", "_").lower()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    filepath  = f"{OUTPUT_PATHS['candidates']}{safe_name}_{timestamp}.json"

    candidates = state.get("unified_candidates", [])
    clean_candidates = []

    for c in candidates:
        clean = {
            "drug_name":      c.get("drug_name", c.get("name", "")),
            "candidate_type": c.get("candidate_type", ""),
            "final_score":    c.get("final_score", 0),
            "targets_hit":    c.get("targets_hit", [c.get("target_gene", "")]),
            "approved":       c.get("approved", False),
            "smiles":         c.get("smiles", ""),
            "score_breakdown": c.get("score_breakdown", {}),
            "rationale":      c.get("literature_evidence", ""),
        }
        clean_candidates.append(clean)

    output = {
        "disease":       disease_name,
        "disease_id":    state.get("disease_ids", {}).get("opentargets_id", ""),
        "data_richness": state.get("data_richness", ""),
        "generated_at":  datetime.now().isoformat(),
        "summary": {
            "total_candidates":  len(candidates),
            "repurposed":        sum(1 for c in candidates
                                     if c.get("candidate_type") == "repurposed"),
            "novel":             sum(1 for c in candidates
                                     if c.get("candidate_type") == "novel"),
            "top_candidate":     clean_candidates[0]["drug_name"]
                                 if clean_candidates else "",
            "top_score":         clean_candidates[0]["final_score"]
                                 if clean_candidates else 0,
        },
        "candidates": clean_candidates,
    }

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"[Reporter] JSON saved → {filepath}")
    return filepath


def run_reporter_agent(state: dict) -> dict:
    """
    Master agent function called by LangGraph.
    Generates all output files.
    """
    print("\n" + "="*55)
    print("  AGENT 7: REPORTER AGENT")
    print("="*55)

    disease_name = state.get("disease_ids", {}).get("canonical_name", "Unknown")
    candidates   = state.get("unified_candidates", [])

    if not candidates:
        state["warnings"].append("Reporter: No candidates to report")
        return state

    print(f"[Reporter] Generating reports for '{disease_name}'...")
    print(f"[Reporter] {len(candidates)} candidates to report")

    # Generate all output files
    csv_path  = generate_csv(candidates, disease_name)
    md_path   = generate_markdown_report(state)
    json_path = generate_json(state)

    # Save knowledge graph visualization
    G = state.get("knowledge_graph")
    if G is not None:
        from core.knowledge_graph import visualize_graph, save_graph_json
        viz_path  = visualize_graph(G, disease_name)
        gjson_path = save_graph_json(G)
        state["report_paths"]["graph_html"] = viz_path
        state["report_paths"]["graph_json"] = gjson_path

    state["report_paths"].update({
        "csv":      csv_path,
        "markdown": md_path,
        "json":     json_path,
    })

    print(f"\n[Reporter] ✅ Complete — files saved:")
    for key, path in state["report_paths"].items():
        if path:
            print(f"  {key:<12} → {path}")

    return state


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Reporter Agent Test ===\n")

    mock_state = {
        "disease_ids": {
            "canonical_name": "Alzheimer disease",
            "opentargets_id": "MONDO_0004975",
            "mesh_id":        "D000544",
        },
        "data_richness": "HIGH",
        "disease_signature": {
            "top_targets":     ["APP", "PSEN1", "APOE", "GRIN1", "ACHE"],
            "target_scores":   {"APP": 0.872, "PSEN1": 0.867, "APOE": 0.770,
                                "GRIN1": 0.704, "ACHE": 0.560},
            "drugged_targets":   ["APP", "PSEN1", "APOE", "GRIN1", "ACHE"],
            "undrugged_targets": ["PSEN2", "SORL1"],
            "top_pathways": [
                {"name": "Alzheimer disease",   "source": "KEGG", "fdr": 2.59e-14,
                 "genes": ["APP", "PSEN1"]},
                {"name": "Cholinergic synapse", "source": "KEGG", "fdr": 1.20e-08,
                 "genes": ["ACHE"]},
            ],
        },
        "raw_omics": {
            "genomics":        [{"gene_symbol": g} for g in
                                ["APP","PSEN1","APOE","GRIN1","ACHE"]],
            "transcriptomics": [{"gene_symbol": g} for g in ["APP","PSEN1"]],
            "proteomics": {
                "APP":   {"druggable": True},
                "PSEN1": {"druggable": True},
                "APOE":  {"druggable": True},
            },
            "ppi_network": {
                "interactions": [{"gene_a": "APP", "gene_b": "PSEN1"}] * 5,
            },
        },
        "unified_candidates": [
            {
                "drug_name":      "LECANEMAB",
                "candidate_type": "repurposed",
                "final_score":    0.9012,
                "targets_hit":    ["APP", "APOE"],
                "approved":       True,
                "max_phase":      4,
                "smiles":         "",
                "interaction_types": ["inhibitor"],
                "score_breakdown": {
                    "omics_overlap": 1.0,
                    "target_confidence": 0.838,
                    "literature_score": 0.82,
                },
                "literature_evidence": "Lecanemab targets amyloid-beta...",
            },
            {
                "drug_name":      "NV-PSEN2-003",
                "candidate_type": "novel",
                "final_score":    0.6234,
                "target_gene":    "PSEN2",
                "targets_hit":    ["PSEN2"],
                "approved":       False,
                "admet_score":    0.872,
                "smiles":         "c1ccc(cc1)C2CC(=O)N(CCNC2=O)c3ccccc3",
                "score_breakdown": {
                    "omics_overlap": 0.818,
                    "target_confidence": 0.655,
                    "admet_score": 0.872,
                    "literature_score": 0.0,
                },
            },
        ],
        "literature_evidence": {
            "LECANEMAB": {
                "paper_count":      8,
                "literature_score": 0.82,
                "rationale":        "Lecanemab is an anti-amyloid antibody...",
                "papers": [{"pmid": "12345", "title": "Lecanemab trial results",
                             "year": 2023}],
            },
        },
        "knowledge_graph": None,
        "report_paths":    {},
        "errors":   [],
        "warnings": [],
    }

    result = run_reporter_agent(mock_state)
    print(f"\n── Report Paths ──")
    for k, v in result["report_paths"].items():
        print(f"  {k}: {v}")