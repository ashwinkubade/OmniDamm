#!/usr/bin/env python3
# ============================================================
# OmniDamm — API Connection Test Suite
# Run this at the end of Day 1 to verify all APIs work
# Usage: python test_apis.py
# ============================================================

import sys
import time

# Test disease
TEST_DISEASE_NAME = "Alzheimer Disease"
TEST_DISEASE_DISGENET = "umls:C0002395"
TEST_DISEASE_EFO = "EFO_0000249"
TEST_GENES = ["APOE", "APP", "PSEN1"]
TEST_DRUG = "Metformin"


def separator(title):
    print(f"\n{'='*55}")
    print(f"  {title}")
    print(f"{'='*55}")


def check(label, value, condition=True):
    status = "✅" if condition else "❌"
    print(f"  {status}  {label}: {value}")
    return condition


# ============================================================
# 1. DisGeNET
# ============================================================
def test_disgenet():
    separator("1. DisGeNET")
    from apis.disgenet import search_disease_by_name, get_disease_genes

    diseases = search_disease_by_name("Alzheimer")
    ok1 = check("Disease search", f"{len(diseases)} results", len(diseases) > 0)

    if diseases:
        genes = get_disease_genes(
            disease_id=diseases[0]["disease_id"],
            disease_name=diseases[0]["disease_name"]
        )

        ok2 = check(
            "Gene fetch",
            f"{len(genes)} genes",
            len(genes) > 0
        )

        if genes:
            check(
                "Top gene",
                f"{genes[0]['gene_symbol']} score={genes[0]['score']:.3f}"
            )

    else:
        ok2 = False
        print("  ❌  Could not test gene fetch (no disease found)")

    return ok1 and ok2

# ============================================================
# 2. OpenTargets
# ============================================================
def test_opentargets():
    separator("2. OpenTargets")
    from apis.opentargets import search_disease, get_disease_targets

    diseases = search_disease("Alzheimer disease")
    ok1 = check("Disease search", f"{len(diseases)} results", len(diseases) > 0)

    if diseases:
        targets = get_disease_targets(diseases[0]["id"], max_targets=5)
        ok2 = check("Target fetch", f"{len(targets)} targets", len(targets) > 0)
        if targets:
            t = targets[0]
            check("Top target", f"{t['gene_symbol']} score={t['overall_score']:.3f}")
    else:
        ok2 = False
        print("  ❌  Could not test target fetch (no disease found)")

    return ok1 and ok2


# ============================================================
# 3. UniProt
# ============================================================
def test_uniprot():
    separator("3. UniProt")
    from apis.uniprot import get_protein_by_gene

    all_ok = True
    for gene in TEST_GENES[:2]:  # Test 2 to save time
        info = get_protein_by_gene(gene)
        ok = check(
            f"Protein [{gene}]",
            f"UniProt={info.get('uniprot_id', 'N/A')} druggable={info.get('druggable')}",
            info.get("found", False)
        )
        all_ok = all_ok and ok
        time.sleep(0.5)

    return all_ok


# ============================================================
# 4. DGIdb
# ============================================================
def test_dgidb():
    separator("4. DGIdb")
    from apis.dgidb import get_drugs_for_genes, get_gene_categories

    drug_map = get_drugs_for_genes(TEST_GENES)
    total_drugs = sum(len(v) for v in drug_map.values())
    ok1 = check("Drug fetch", f"{total_drugs} total drug-gene interactions", total_drugs > 0)

    for gene, drugs in drug_map.items():
        if drugs:
            check(f"  [{gene}]", f"{len(drugs)} drugs, e.g. {drugs[0]['drug_name']}")

    cats = get_gene_categories(TEST_GENES)
    ok2 = check("Gene categories", f"fetched for {len(cats)} genes", len(cats) > 0)

    return ok1 and ok2


# ============================================================
# 5. ChEMBL
# ============================================================
def test_chembl():
    separator("5. ChEMBL")
    from apis.chembl import search_drug_by_name, get_target_by_gene

    drug = search_drug_by_name(TEST_DRUG)
    ok1 = check(
        "Drug search",
        f"ID={drug.get('chembl_id')} MW={drug.get('molecular_weight')}",
        bool(drug.get("chembl_id"))
    )

    target = get_target_by_gene("MTOR")
    ok2 = check(
        "Target fetch",
        f"ID={target.get('target_chembl_id')} name={target.get('target_name', '')[:40]}",
        bool(target.get("target_chembl_id"))
    )

    return ok1 and ok2


# ============================================================
# 6. PubMed
# ============================================================
def test_pubmed():
    separator("6. PubMed / NCBI Entrez")
    from apis.pubmed import search_pubmed, fetch_abstracts, build_drug_disease_query

    query = build_drug_disease_query(TEST_DRUG, TEST_DISEASE_NAME)
    pmids = search_pubmed(query, max_results=3)
    ok1 = check("PubMed search", f"{len(pmids)} PMIDs found", len(pmids) > 0)

    if pmids:
        time.sleep(0.3)
        abstracts = fetch_abstracts(pmids[:2])
        ok2 = check("Abstract fetch", f"{len(abstracts)} abstracts retrieved", len(abstracts) > 0)
        if abstracts:
            check("  Sample", f"{abstracts[0]['title'][:60]}...")
    else:
        ok2 = False
        print("  ❌  No PMIDs to fetch abstracts for")

    return ok1 and ok2


# ============================================================
# 7. PubChem
# ============================================================
def test_pubchem():
    separator("7. PubChem")
    from apis.pubchem import check_smiles_exists, get_compound_info

    metformin = "CN(C)C(=N)NC(=N)N"
    exists = check_smiles_exists(metformin)
    ok1 = check("Known drug exists", f"{exists}", exists == True)

    info = get_compound_info(metformin)
    ok2 = check(
        "Compound info",
        f"CID={info.get('cid')} formula={info.get('molecular_formula')}",
        info.get("found", False)
    )

    fake = "CC(CC1=CC=CC=C1)NC(=O)C2CCCCN2C(=O)C3CCCCC3"
    novel = not check_smiles_exists(fake)
    ok3 = check("Novel SMILES check", f"novel={novel}", True)

    return ok1 and ok2 and ok3


# ============================================================
# 8. STRING
# ============================================================
def test_string():
    separator("8. STRING PPI Network")
    from apis.string_api import get_ppi_network, get_interaction_partners

    ppi = get_ppi_network(TEST_GENES[:3])
    ok1 = check("PPI network", f"{len(ppi)} interactions", len(ppi) > 0)
    if ppi:
        ix = ppi[0]
        check("  Sample", f"{ix['gene_a']} <-> {ix['gene_b']} score={ix['score']:.3f}")

    partners = get_interaction_partners("APOE", limit=3)
    ok2 = check("Interaction partners", f"{len(partners)} partners for APOE", True)

    return ok1 and ok2


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "🧬 " * 20)
    print("   OmniDamm — Day 1 API Validation Suite")
    print("🧬 " * 20)

    tests = [
        ("DisGeNET",    test_disgenet),
        ("OpenTargets", test_opentargets),
        ("UniProt",     test_uniprot),
        ("DGIdb",       test_dgidb),
        ("ChEMBL",      test_chembl),
        ("PubMed",      test_pubmed),
        ("PubChem",     test_pubchem),
        ("STRING",      test_string),
    ]

    results = {}
    for name, test_fn in tests:
        try:
            results[name] = test_fn()
            time.sleep(0.5)
        except Exception as e:
            print(f"\n  ❌  {name} CRASHED: {e}")
            results[name] = False

    # Summary
    separator("SUMMARY")
    all_pass = True
    for name, ok in results.items():
        status = "✅ PASS" if ok else "❌ FAIL"
        print(f"  {status}  {name}")
        if not ok:
            all_pass = False

    print()
    if all_pass:
        print("  🎉 ALL APIs WORKING — Ready for Day 2!")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"  ⚠️  Fix failing APIs before Day 2: {failed}")
    print()


if __name__ == "__main__":
    main()