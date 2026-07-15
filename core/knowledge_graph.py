# ============================================================
# OmniDamm — Knowledge Graph
# NetworkX graph connecting Disease → Genes → Drugs → Evidence
# Visualized with Pyvis as interactive HTML
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import networkx as nx
import json
from config import OUTPUT_PATHS


# ── Node type constants ──
NODE_DISEASE  = "disease"
NODE_GENE     = "gene"
NODE_PROTEIN  = "protein"
NODE_DRUG     = "drug"
NODE_PATHWAY  = "pathway"
NODE_PAPER    = "paper"

# ── Node colors for visualization ──
NODE_COLORS = {
    NODE_DISEASE: "#E74C3C",   # Red
    NODE_GENE:    "#3498DB",   # Blue
    NODE_PROTEIN: "#2ECC71",   # Green
    NODE_DRUG:    "#F39C12",   # Orange
    NODE_PATHWAY: "#9B59B6",   # Purple
    NODE_PAPER:   "#95A5A6",   # Gray
}

NODE_SIZES = {
    NODE_DISEASE: 40,
    NODE_GENE:    25,
    NODE_PROTEIN: 20,
    NODE_DRUG:    30,
    NODE_PATHWAY: 22,
    NODE_PAPER:   15,
}


def build_graph(disease_name: str, disease_signature: dict,
                raw_omics: dict) -> nx.Graph:
    """
    Build the core knowledge graph from disease signature + omics data.

    Nodes: Disease, Genes, Proteins, Pathways
    Edges:
        Disease ──has_target──► Gene     (weight = omics score)
        Gene    ──encodes──►    Protein
        Gene    ──in_pathway──► Pathway
        Gene    ──interacts──►  Gene     (PPI)

    Returns: NetworkX DiGraph
    """
    G = nx.DiGraph()

    # ── Disease node ──
    G.add_node(
        disease_name,
        node_type  = NODE_DISEASE,
        color      = NODE_COLORS[NODE_DISEASE],
        size       = NODE_SIZES[NODE_DISEASE],
        label      = disease_name,
    )

    # ── Gene/target nodes ──
    targets    = disease_signature.get("top_targets", [])
    scores     = disease_signature.get("target_scores", {})
    proteomics = raw_omics.get("proteomics", {})

    for gene in targets:
        score = float(scores.get(gene, 0))

        G.add_node(
            gene,
            node_type = NODE_GENE,
            color     = NODE_COLORS[NODE_GENE],
            size      = NODE_SIZES[NODE_GENE] + int(score * 10),
            label     = gene,
            score     = score,
        )

        # Disease → Gene edge
        G.add_edge(
            disease_name, gene,
            edge_type = "has_target",
            weight    = score,
            label     = f"score={score:.2f}",
        )

        # Gene → Protein edge
        p = proteomics.get(gene, {})
        if p.get("found") and p.get("protein_name"):
            prot_node = f"{gene}_protein"
            G.add_node(
                prot_node,
                node_type    = NODE_PROTEIN,
                color        = NODE_COLORS[NODE_PROTEIN],
                size         = NODE_SIZES[NODE_PROTEIN],
                label        = p["protein_name"][:30],
                druggable    = p.get("druggable", False),
                has_structure= p.get("has_structure", False),
            )
            G.add_edge(gene, prot_node, edge_type="encodes", weight=1.0)

    # ── PPI edges (gene-gene interactions) ──
    ppi = raw_omics.get("ppi_network", {}).get("interactions", [])
    gene_set = set(targets)

    for ix in ppi:
        gene_a = ix.get("gene_a", "")
        gene_b = ix.get("gene_b", "")
        score  = float(ix.get("score", 0))

        # Only add edges between genes already in our graph
        if gene_a in gene_set and gene_b in gene_set:
            if not G.has_edge(gene_a, gene_b):
                G.add_edge(
                    gene_a, gene_b,
                    edge_type = "interacts_with",
                    weight    = score,
                    label     = f"PPI={score:.2f}",
                )

    # ── Pathway nodes ──
    enrichment = raw_omics.get("ppi_network", {}).get("enrichment", {})
    kegg       = enrichment.get("KEGG", [])

    for pathway in kegg[:5]:  # Top 5 KEGG pathways
        p_name = pathway.get("term", "")
        if not p_name:
            continue

        p_node = f"pathway:{p_name}"
        G.add_node(
            p_node,
            node_type = NODE_PATHWAY,
            color     = NODE_COLORS[NODE_PATHWAY],
            size      = NODE_SIZES[NODE_PATHWAY],
            label     = p_name[:30],
            pvalue    = pathway.get("pvalue", 1.0),
        )

        # Connect pathway genes to pathway node
        for gene in pathway.get("genes", [])[:5]:
            if gene in gene_set:
                G.add_edge(gene, p_node, edge_type="in_pathway", weight=0.5)

    return G


def add_drug_nodes(G: nx.DiGraph, repurposed_drugs: list,
                   novel_molecules: list) -> nx.DiGraph:
    """
    Add drug nodes to existing graph.
    Called by Repurposing Agent + Discovery Agent.

    Edges: Gene ──targeted_by──► Drug
    """
    # ── Repurposed drugs ──
    for drug in repurposed_drugs:
        drug_name  = drug.get("drug_name", "")
        targets_hit = drug.get("targets_hit", [])
        score      = float(drug.get("repurposing_score", 0))

        if not drug_name:
            continue

        G.add_node(
            drug_name,
            node_type       = NODE_DRUG,
            color           = NODE_COLORS[NODE_DRUG],
            size            = NODE_SIZES[NODE_DRUG],
            label           = drug_name,
            candidate_type  = "repurposed",
            score           = score,
        )

        for gene in targets_hit:
            if G.has_node(gene):
                G.add_edge(
                    gene, drug_name,
                    edge_type = "targeted_by",
                    weight    = score,
                )

    # ── Novel molecules ──
    for mol in novel_molecules:
        mol_name   = mol.get("name", mol.get("smiles", "Novel")[:15])
        target_gene = mol.get("target_gene", "")
        score      = float(mol.get("admet_score", 0))

        G.add_node(
            mol_name,
            node_type      = NODE_DRUG,
            color          = "#E67E22",   # Darker orange for novel
            size           = NODE_SIZES[NODE_DRUG],
            label          = mol_name,
            candidate_type = "novel",
            score          = score,
            smiles         = mol.get("smiles", ""),
        )

        if target_gene and G.has_node(target_gene):
            G.add_edge(
                target_gene, mol_name,
                edge_type = "targeted_by",
                weight    = score,
            )

    return G


def add_evidence_nodes(G: nx.DiGraph, literature_evidence: dict) -> nx.DiGraph:
    """
    Add PubMed paper nodes to graph.
    Called by RAG Agent.

    Edges: Drug ──supported_by──► Paper
    """
    for drug_name, evidence in literature_evidence.items():
        papers = evidence.get("papers", [])
        for paper in papers[:3]:   # Max 3 papers per drug
            pmid  = paper.get("pmid", "")
            title = paper.get("title", "")[:40]
            if not pmid:
                continue

            p_node = f"pmid:{pmid}"
            G.add_node(
                p_node,
                node_type = NODE_PAPER,
                color     = NODE_COLORS[NODE_PAPER],
                size      = NODE_SIZES[NODE_PAPER],
                label     = f"PMID:{pmid}",
                title     = title,
                year      = paper.get("year", 0),
            )

            if G.has_node(drug_name):
                G.add_edge(
                    drug_name, p_node,
                    edge_type = "supported_by",
                    weight    = 0.3,
                )

    return G


def get_graph_stats(G: nx.DiGraph) -> dict:
    """Return summary statistics about the graph."""
    node_types = {}
    for _, data in G.nodes(data=True):
        ntype = data.get("node_type", "unknown")
        node_types[ntype] = node_types.get(ntype, 0) + 1

    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "node_types":  node_types,
        "density":     round(nx.density(G), 4),
    }


def visualize_graph(G: nx.DiGraph, disease_name: str,
                    output_path: str = None) -> str:
    """
    Generate interactive Pyvis HTML visualization.

    Returns: Path to saved HTML file
    """
    try:
        from pyvis.network import Network
    except ImportError:
        print("[KnowledgeGraph] pyvis not installed — skipping visualization")
        return ""

    if output_path is None:
        safe_name  = disease_name.replace(" ", "_").lower()
        output_path = f"{OUTPUT_PATHS['graphs']}{safe_name}_graph.html"

    os.makedirs(OUTPUT_PATHS["graphs"], exist_ok=True)

    net = Network(
        height="750px",
        width="100%",
        bgcolor="#1a1a2e",
        font_color="white",
        directed=True,
    )
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=150)

    # Add nodes
    for node, data in G.nodes(data=True):
        net.add_node(
            node,
            label = data.get("label", str(node)),
            color = data.get("color", "#CCCCCC"),
            size  = data.get("size", 15),
            title = _build_tooltip(node, data),
        )

    # Add edges
    for src, dst, data in G.edges(data=True):
        net.add_edge(
            src, dst,
            title  = data.get("edge_type", ""),
            width  = max(1, int(data.get("weight", 0.5) * 3)),
            color  = "#555555",
        )

    net.save_graph(output_path)
    print(f"[KnowledgeGraph] Graph saved → {output_path}")
    return output_path


def _build_tooltip(node: str, data: dict) -> str:
    """Build HTML tooltip for node hover."""
    lines = [f"<b>{node}</b>", f"Type: {data.get('node_type', '')}"]
    if "score" in data:
        lines.append(f"Score: {data['score']:.3f}")
    if "druggable" in data:
        lines.append(f"Druggable: {data['druggable']}")
    if "has_structure" in data:
        lines.append(f"Has structure: {data['has_structure']}")
    if "pvalue" in data:
        lines.append(f"FDR: {data['pvalue']:.2e}")
    return "<br>".join(lines)


def save_graph_json(G: nx.DiGraph, output_path: str = None) -> str:
    """Save graph as JSON for downstream use."""
    data = nx.node_link_data(G)
    if output_path is None:
        output_path = f"{OUTPUT_PATHS['graphs']}graph.json"
    os.makedirs(OUTPUT_PATHS["graphs"], exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2, default=str)
    return output_path


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Knowledge Graph Test ===\n")

    # Mock disease signature
    mock_signature = {
        "top_targets":  ["APP", "PSEN1", "APOE", "MAPT", "BIN1"],
        "target_scores": {
            "APP":   0.872, "PSEN1": 0.867,
            "APOE":  0.770, "MAPT":  0.650, "BIN1": 0.520
        },
    }

    # Mock raw omics
    mock_omics = {
        "proteomics": {
            "APP":   {"found": True, "protein_name": "Amyloid precursor protein",
                      "druggable": True, "has_structure": True, "function": "...", "pathways": []},
            "PSEN1": {"found": True, "protein_name": "Presenilin-1",
                      "druggable": True, "has_structure": True, "function": "...", "pathways": []},
            "APOE":  {"found": True, "protein_name": "Apolipoprotein E",
                      "druggable": True, "has_structure": True, "function": "...", "pathways": []},
        },
        "ppi_network": {
            "interactions": [
                {"gene_a": "APP",  "gene_b": "PSEN1", "score": 0.999},
                {"gene_a": "APOE", "gene_b": "APP",   "score": 0.999},
                {"gene_a": "MAPT", "gene_b": "APP",   "score": 0.995},
            ],
            "enrichment": {
                "KEGG": [
                    {"term": "Alzheimer disease", "pvalue": 2.59e-14,
                     "genes": ["APP", "PSEN1", "APOE", "MAPT"]},
                ]
            }
        }
    }

    G = build_graph("Alzheimer disease", mock_signature, mock_omics)
    stats = get_graph_stats(G)

    print(f"Graph built:")
    print(f"  Nodes: {stats['total_nodes']}")
    print(f"  Edges: {stats['total_edges']}")
    print(f"  Types: {stats['node_types']}")
    print(f"  Density: {stats['density']}")

    # Test visualization
    path = visualize_graph(G, "Alzheimer disease", "outputs/graphs/test_graph.html")
    if path:
        print(f"\n  ✅ Graph HTML saved to {path}")

    # Save JSON
    json_path = save_graph_json(G, "outputs/graphs/test_graph.json")
    print(f"  ✅ Graph JSON saved to {json_path}")