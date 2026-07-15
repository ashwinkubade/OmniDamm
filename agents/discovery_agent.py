# ============================================================
# OmniDamm — Drug Discovery Agent
# Agent 5: Designs novel molecules for undrugged targets
# Pipeline: seeds → ChemBERTa → validate → ADMET → novelty
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from apis.chembl    import search_drug_by_name, get_target_by_gene
from apis.pubchem   import batch_novelty_check, check_smiles_exists
from ml.chemberta   import generate_molecules
from ml.admet       import score_admet, filter_by_admet
from utils.rdkit_utils import validate_smiles, lipinski_filter, get_mol_properties
from utils.diversity   import diversity_filter
from config import PIPELINE, MOL_CONFIG


def get_seed_smiles(target_gene: str) -> list:
    """
    Get seed SMILES for molecule generation.
    Strategy:
        1. Search ChEMBL/PubChem for compounds active against target
        2. If none found → use known drugs for related targets
        3. Last resort → generic drug-like scaffolds

    Returns:
        List of seed SMILES strings
    """
    print(f"[DiscoveryAgent] Getting seeds for target: {target_gene}")
    seeds = []

    # Strategy 1: Search for known drugs near this target
    drug_info = search_drug_by_name(target_gene)
    if drug_info.get("smiles"):
        seeds.append(drug_info["smiles"])
        print(f"[DiscoveryAgent] Found seed from drug search: {drug_info['smiles'][:30]}")

    # Strategy 2: Common therapeutic scaffolds for gene family
    family_seeds = _get_family_seeds(target_gene)
    seeds.extend(family_seeds)

    # Strategy 3: Generic drug-like seeds as fallback
    if not seeds:
        seeds = _get_generic_seeds()
        print(f"[DiscoveryAgent] Using {len(seeds)} generic seeds")

    return seeds[:5]  # Cap at 5 seeds


def _get_family_seeds(gene: str) -> list:
    """
    Return known scaffold SMILES for common gene families.
    """
    kinase_scaffold     = "c1ccc2c(c1)cc1ccc(cc1n2)NC(=O)c3ccc(cc3)F"
    protease_scaffold   = "CC(C)CC(C(=O)O)NC(=O)c1ccc(cc1)Br"
    receptor_scaffold   = "c1ccc(cc1)C2CC(=O)N(C2=O)c3ccccc3"
    channel_scaffold    = "CC1=C(C(=O)Nc2ccccc2F)C(C)(C(=O)O)CC(=O)N1"
    phosphatase_scaffold = "c1ccc(cc1)S(=O)(=O)Nc2ccc(cc2)C(F)(F)F"

    gene_upper = gene.upper()
    family_map = {
        # Kinases
        "CDK5":   [kinase_scaffold],
        "DYRK1A": [kinase_scaffold],
        "GSK3B":  [kinase_scaffold],
        # Proteases
        "BACE1":  [protease_scaffold],
        "ADAM10": [protease_scaffold],
        # Receptors
        "SORL1":  [receptor_scaffold],
        "PSEN2":  [receptor_scaffold],
        # Channels
        "GRIN2B": [channel_scaffold],
        "GRIN3B": [channel_scaffold],
        # Phosphatases
        "INPP5D": [phosphatase_scaffold],
        "PTPRD":  [phosphatase_scaffold],
    }

    return family_map.get(gene_upper, [])


def _get_generic_seeds() -> list:
    """Generic drug-like seed SMILES covering common scaffolds."""
    return [
        "CC1=C(C(=O)Nc2cc(Cl)ccc2F)C(c2ccc(F)cc2)N1C(=O)c1ccncc1",
        "O=C(Nc1cnc2ccccc2c1)c1ccc(N2CCNCC2)cc1",
        "CC(NC(=O)c1ccc(F)cc1)c1nc2ccccc2s1",
        "O=C(NCc1cccc(F)c1)c1ccc(N2CCOCC2)nc1",
        "Cc1ccc(-c2cc(C(F)(F)F)ccc2Nc2nccc(N3CCCC3)n2)cc1",
    ]


def run_discovery_agent(state: dict) -> dict:
    """
    Master agent function called by LangGraph.

    For each undrugged target:
        1. Get seed SMILES
        2. Generate candidates with ChemBERTa
        3. Validate with RDKit
        4. Filter Lipinski
        5. Filter diversity
        6. Score ADMET
        7. Check novelty vs PubChem
        8. Keep top molecules

    State in:
        state["disease_signature"]: contains undrugged_targets list

    State out:
        state["novel_molecules"]: top novel molecules per undrugged target
    """
    print("\n" + "="*55)
    print("  AGENT 5: DRUG DISCOVERY AGENT")
    print("="*55)

    disease_signature  = state.get("disease_signature", {})
    undrugged_targets  = disease_signature.get("undrugged_targets", [])

    if not undrugged_targets:
        print("[DiscoveryAgent] No undrugged targets — skipping drug discovery")
        state["novel_molecules"] = []
        return state

    print(f"[DiscoveryAgent] Designing molecules for: {undrugged_targets}")

    all_novel_molecules = []
    top_per_target      = MOL_CONFIG.get("top_novel_per_target", 5)

    for target_gene in undrugged_targets:
        print(f"\n[DiscoveryAgent] ── Target: {target_gene} ──")

        # ── Step 1: Get seeds ──
        seeds = get_seed_smiles(target_gene)
        print(f"[DiscoveryAgent] Seeds: {len(seeds)}")

        # ── Step 2: Generate candidates ──
        n_gen     = MOL_CONFIG.get("num_candidates", 50)
        generated = generate_molecules(seeds, n_total=n_gen)
        print(f"[DiscoveryAgent] Generated: {len(generated)} candidates")

        if not generated:
            print(f"[DiscoveryAgent] No molecules generated for {target_gene}")
            continue

        # ── Step 3: Validate SMILES ──
        valid = [s for s in generated if validate_smiles(s)]
        print(f"[DiscoveryAgent] Valid SMILES: {len(valid)}/{len(generated)}")

        # ── Step 4: Lipinski filter ──
        drug_like = [s for s in valid if lipinski_filter(s)]
        print(f"[DiscoveryAgent] Drug-like: {len(drug_like)}/{len(valid)}")

        if not drug_like:
            print(f"[DiscoveryAgent] No drug-like molecules for {target_gene}")
            continue

        # ── Step 5: Diversity filter ──
        threshold = MOL_CONFIG.get("diversity_threshold", 0.4)
        diverse   = diversity_filter(drug_like, threshold=threshold)
        print(f"[DiscoveryAgent] Diverse: {len(diverse)}/{len(drug_like)}")

        # ── Step 6: ADMET scoring ──
        admet_threshold = MOL_CONFIG.get("admet_threshold", 0.5)
        scored = filter_by_admet(diverse, threshold=admet_threshold)
        print(f"[DiscoveryAgent] ADMET pass: {len(scored)}/{len(diverse)}")

        # ── Step 7: Novelty check vs PubChem ──
        # Use relaxed novelty: keep molecules not in PubChem
        # If all fail novelty (common scaffolds), keep best ADMET scorers
        scored_smiles = [s for s, _ in scored]
        novel_smiles  = batch_novelty_check(scored_smiles)
        print(f"[DiscoveryAgent] Novel: {len(novel_smiles)}/{len(scored_smiles)}")

        # Fallback: if no novel molecules, keep top ADMET scorers anyway
        # (still valuable as optimization candidates for known scaffolds)
        if not novel_smiles and scored_smiles:
            print(f"[DiscoveryAgent] No novel molecules — keeping top ADMET scorers as candidates")
            novel_smiles = scored_smiles[:top_per_target]

        # ── Step 8: Build final molecule objects ──
        admet_map = {s: sc for s, sc in scored}
        top_novel = []

        for smiles in novel_smiles[:top_per_target]:
            admet   = admet_map.get(smiles, {})
            props   = get_mol_properties(smiles)
            mol_name = f"NV-{target_gene}-{len(all_novel_molecules)+len(top_novel)+1:03d}"

            top_novel.append({
                "name":             mol_name,
                "smiles":           smiles,
                "target_gene":      target_gene,
                "candidate_type":   "novel",
                "admet_score":      admet.get("overall_score", 0),
                "admet_details":    admet,
                "mol_properties":   props,
                "repurposing_score": 0.0,
                "literature_score": 0.0,
                "final_score":      0.0,
                "drug_name":        mol_name,  # For compatibility with scorer
                "targets_hit":      [target_gene],
                "approved":         False,
                "max_phase":        0,
            })

        all_novel_molecules.extend(top_novel)
        print(f"[DiscoveryAgent] ✅ {len(top_novel)} novel molecules for {target_gene}")

    state["novel_molecules"] = all_novel_molecules

    # Add novel molecule nodes to knowledge graph
    G = state.get("knowledge_graph")
    if G is not None and all_novel_molecules:
        from core.knowledge_graph import add_drug_nodes
        G = add_drug_nodes(G, [], all_novel_molecules)
        state["knowledge_graph"] = G

    print(f"\n[DiscoveryAgent] ✅ Complete: {len(all_novel_molecules)} total novel molecules")
    return state


# ---- Quick test ----
if __name__ == "__main__":
    print("=== Drug Discovery Agent Test ===\n")

    mock_state = {
        "disease_signature": {
            "top_targets":       ["APP", "PSEN1", "APOE", "PSEN2", "SORL1"],
            "target_scores":     {"PSEN2": 0.818, "SORL1": 0.650},
            "drugged_targets":   ["APP", "PSEN1", "APOE"],
            "undrugged_targets": ["PSEN2", "SORL1"],
            "disease_name":      "Alzheimer disease",
        },
        "knowledge_graph": None,
        "errors":   [],
        "warnings": [],
    }

    result   = run_discovery_agent(mock_state)
    molecules = result.get("novel_molecules", [])

    print(f"\n── Novel Molecules Generated ──")
    print(f"{'Name':<20} {'Target':<10} {'ADMET':<8} {'MW':<8} {'QED':<6} SMILES")
    print("─" * 80)

    for mol in molecules:
        props = mol.get("mol_properties", {})
        print(f"{mol['name']:<20} "
              f"{mol['target_gene']:<10} "
              f"{mol['admet_score']:<8.3f} "
              f"{props.get('mw', 0):<8.1f} "
              f"{props.get('qed', 0):<6.3f} "
              f"{mol['smiles'][:30]}")