# ============================================================
# OmniDamm — PubChem API Client
# Novelty checking for generated molecules
# Docs: https://pubchemdocs.ncbi.nlm.nih.gov/pug-rest
# No API key needed
# ============================================================

import requests
import time

BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def check_smiles_exists(smiles: str) -> bool:
    """
    Check if a SMILES string already exists in PubChem.
    Returns True if found (not novel), False if novel.
    """
    url = f"{BASE_URL}/compound/smiles/cids/JSON"
    params = {"smiles": smiles}

    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 404:
            return False  # Not found — novel!
        resp.raise_for_status()
        data = resp.json()
        cids = data.get("IdentifierList", {}).get("CID", [])
        return len(cids) > 0

    except requests.exceptions.HTTPError:
        return False
    except Exception as e:
        print(f"[PubChem] Error checking SMILES: {e}")
        return False  # Assume novel if check fails


def get_compound_info(smiles: str) -> dict:
    """
    Fetch compound properties from PubChem by SMILES.

    Returns:
        {
            "cid": 4091,
            "iupac_name": "...",
            "molecular_formula": "C4H11N5",
            "molecular_weight": 129.16,
            "smiles": "CN(C)C(=N)NC(=N)N",
            "inchikey": "XLFWDASMENKTKL-UHFFFAOYSA-N",
            "found": True
        }
    """
    url = f"{BASE_URL}/compound/smiles/property/IUPACName,MolecularFormula,MolecularWeight,CanonicalSMILES,InChIKey/JSON"
    params = {"smiles": smiles}

    try:
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code == 404:
            return {"found": False, "smiles": smiles}
        resp.raise_for_status()
        data = resp.json()
        props = data.get("PropertyTable", {}).get("Properties", [])

        if not props:
            return {"found": False, "smiles": smiles}

        p = props[0]
        return {
            "cid":               p.get("CID", 0),
            "iupac_name":        p.get("IUPACName", ""),
            "molecular_formula": p.get("MolecularFormula", ""),
            "molecular_weight":  float(p.get("MolecularWeight", 0) or 0),
            "smiles":            p.get("CanonicalSMILES", smiles),
            "inchikey":          p.get("InChIKey", ""),
            "found":             True,
        }

    except Exception as e:
        print(f"[PubChem] Error fetching compound info: {e}")
        return {"found": False, "smiles": smiles}


def batch_novelty_check(smiles_list: list) -> list:
    """
    Filter a list of SMILES to keep only novel compounds (not in PubChem).

    Returns:
        List of SMILES strings that are NOT in PubChem
    """
    novel = []
    for i, smiles in enumerate(smiles_list):
        exists = check_smiles_exists(smiles)
        if not exists:
            novel.append(smiles)
        time.sleep(0.2)  # Rate limit

    print(f"[PubChem] Novelty check: {len(novel)}/{len(smiles_list)} novel molecules")
    return novel


def get_similar_compounds(smiles: str, threshold: int = 90, max_results: int = 10) -> list:
    """
    Find similar compounds in PubChem using Tanimoto similarity.
    Useful for finding seed molecules for drug discovery.

    Args:
        smiles:     Query SMILES
        threshold:  Tanimoto threshold (0-100)
        max_results: Max compounds to return

    Returns:
        List of CIDs of similar compounds
    """
    url = f"{BASE_URL}/compound/similarity/smiles/cids/JSON"
    params = {
        "smiles":    smiles,
        "Threshold": threshold,
        "MaxRecords": max_results,
    }

    try:
        resp = requests.get(url, params=params, timeout=20)
        if resp.status_code == 404:
            return []
        resp.raise_for_status()
        data = resp.json()
        return data.get("IdentifierList", {}).get("CID", [])

    except Exception as e:
        print(f"[PubChem] Error finding similar compounds: {e}")
        return []


# ---- Quick test ----
if __name__ == "__main__":
    print("=== PubChem API Test ===\n")

    # Test with a known drug (Metformin)
    metformin_smiles = "CN(C)C(=N)NC(=N)N"
    print(f"[1] Checking if Metformin SMILES exists in PubChem...")
    exists = check_smiles_exists(metformin_smiles)
    print(f"  Exists: {exists} (should be True)")

    print(f"\n[2] Fetching Metformin compound info...")
    info = get_compound_info(metformin_smiles)
    print(f"  CID:     {info.get('cid')}")
    print(f"  Formula: {info.get('molecular_formula')}")
    print(f"  MW:      {info.get('molecular_weight')}")

    # Test with a fake/novel SMILES
    fake_smiles = "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    print(f"\n[3] Checking a likely novel SMILES...")
    exists2 = check_smiles_exists(fake_smiles)
    print(f"  Exists: {exists2}")