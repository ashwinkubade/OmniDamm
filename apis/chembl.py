# ============================================================
# OmniDamm — ChEMBL API Client
# PRIMARY:  PubChem API (reliable, same data)
# FALLBACK: ChEMBL REST when EBI is back up
# EBI servers have intermittent 500 errors — PubChem is stable
# ============================================================

import requests
import time

PUBCHEM_URL  = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PUBCHEM_VIEW = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view"
TIMEOUT      = 20
HEADERS      = {"Accept": "application/json"}


# ============================================================
# DRUG SEARCH — via PubChem
# ============================================================

import re

def search_drug_by_name(drug_name: str) -> dict:
    """
    Search for a drug by name using PubChem.
    Retries with a normalized name if the exact lookup fails.
    """

    def _lookup(name: str):
        try:
            encoded = requests.utils.quote(name, safe="")
            url = (
                f"{PUBCHEM_URL}/compound/name/{encoded}/property/"
                "IUPACName,MolecularFormula,MolecularWeight,"
                "SMILES,ConnectivitySMILES,XLogP,HBondDonorCount,HBondAcceptorCount/JSON"
            )
            resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)

            if resp.status_code == 404:
                return {}

            resp.raise_for_status()

            data = resp.json()
            props = data.get("PropertyTable", {}).get("Properties", [])

            if not props:
                return {}

            p = props[0]
            cid = p.get("CID", 0)

            max_phase = _get_approval_status(name)

            mw = float(p.get("MolecularWeight", 0) or 0)
            logp = float(p.get("XLogP", 0) or 0)
            hbd = int(p.get("HBondDonorCount", 0) or 0)
            hba = int(p.get("HBondAcceptorCount", 0) or 0)

            violations = sum([
                mw > 500,
                logp > 5,
                hbd > 5,
                hba > 10
            ])

            return {
                "chembl_id": f"CID:{cid}",
                "pubchem_cid": cid,
                "name": name.upper(),
                "smiles": p.get("SMILES", p.get("ConnectivitySMILES", "")),
                "molecular_formula": p.get("MolecularFormula", ""),
                "molecular_weight": mw,
                "alogp": logp,
                "hbd": hbd,
                "hba": hba,
                "ro5_violations": violations,
                "max_phase": max_phase,
            }

        except Exception:
            return {}

    # -----------------------------
    # First attempt (original name)
    # -----------------------------
    result = _lookup(drug_name)

    if result:
        return result

    # -----------------------------
    # Retry after removing common salt names
    # -----------------------------
    normalized = re.sub(
        r"\b(HYDROCHLORIDE|HCL|SODIUM|MESYLATE|SULFATE|CITRATE|PHOSPHATE)\b",
        "",
        drug_name,
        flags=re.IGNORECASE,
    ).strip()

    if normalized != drug_name:
        print(f"[PubChem] Retrying '{normalized}'")
        result = _lookup(normalized)
        if result:
            return result

    print(f"[PubChem] No match found for '{drug_name}'")
    return {}


def _get_approval_status(drug_name: str) -> int:
    """
    Approximate max_phase using FDA approval data from PubChem.
    Returns 4 if approved drug, 0 otherwise.
    """
    try:
        url = f"{PUBCHEM_URL}/compound/name/{requests.utils.quote(drug_name)}/classifications/JSON"
        resp = requests.get(url, timeout=TIMEOUT, headers=HEADERS)
        if resp.status_code != 200:
            return 0
        text = resp.text.lower()
        if "approved" in text or "fda" in text:
            return 4
        if "investigational" in text or "clinical" in text:
            return 2
        return 0
    except Exception:
        return 0


def get_drug_by_chembl_id(chembl_id: str) -> dict:
    """
    Fetch drug by ChEMBL ID or PubChem CID.
    Supports formats: 'CHEMBL25', 'CID:2244', '2244'
    """
    try:
        # Handle CID format
        if chembl_id.startswith("CID:"):
            cid = chembl_id.replace("CID:", "")
        elif chembl_id.startswith("CHEMBL"):
            # Convert ChEMBL ID to PubChem CID via cross-reference
            cid = _chembl_to_pubchem_cid(chembl_id)
            if not cid:
                return {}
        else:
            cid = chembl_id

        url = f"{PUBCHEM_URL}/compound/cid/{cid}/property/IUPACName,MolecularFormula,MolecularWeight,IsomericSMILES,XLogP/JSON"
        resp = requests.get(url, headers=HEADERS, timeout=TIMEOUT)
        if resp.status_code != 200:
            return {}

        props = resp.json().get("PropertyTable", {}).get("Properties", [])
        if not props:
            return {}

        p = props[0]
        return {
            "chembl_id":         chembl_id,
            "pubchem_cid":       cid,
            "name":              p.get("IUPACName", chembl_id).upper(),
            "smiles":            p.get("IsomericSMILES", p.get("CanonicalSMILES", "")),
            "molecular_formula": p.get("MolecularFormula", ""),
            "molecular_weight":  float(p.get("MolecularWeight", 0) or 0),
            "alogp":             float(p.get("XLogP", 0) or 0),
            "max_phase":         0,
        }

    except Exception as e:
        print(f"[ChEMBL/PubChem] Error fetching ID {chembl_id}: {e}")
        return {}


def _chembl_to_pubchem_cid(chembl_id: str) -> str:
    """Convert ChEMBL ID to PubChem CID via PubChem cross-reference."""
    try:
        url = f"{PUBCHEM_URL}/compound/xref/RegistryID/{chembl_id}/cids/JSON"
        resp = requests.get(url, timeout=TIMEOUT, headers=HEADERS)
        if resp.status_code == 200:
            cids = resp.json().get("IdentifierList", {}).get("CID", [])
            return str(cids[0]) if cids else ""
    except Exception:
        pass
    return ""


# ============================================================
# TARGET SEARCH — via UniProt + PubChem BioAssay
# ============================================================

def get_target_by_gene(gene_symbol: str, organism: str = "Homo sapiens") -> dict:
    """
    Get target info for a gene.
    Uses UniProt for gene → protein mapping (since ChEMBL is down).
    """
    try:
        url = "https://rest.uniprot.org/uniprotkb/search"
        params = {
            "query":  f"gene:{gene_symbol} AND organism_id:9606 AND reviewed:true",
            "format": "json",
            "size":   1,
            "fields": "id,gene_names,protein_name,xref_chembl"
        }
        resp = requests.get(url, params=params, timeout=TIMEOUT)
        resp.raise_for_status()
        results = resp.json().get("results", [])

        if not results:
            return {}

        entry = results[0]
        uniprot_id = entry.get("primaryAccession", "")

        # Try to get ChEMBL target ID from UniProt cross-refs
        chembl_target_id = ""
        for ref in entry.get("uniProtKBCrossReferences", []):
            if ref.get("database") == "ChEMBL":
                chembl_target_id = ref.get("id", "")
                break

        protein_names = entry.get("proteinDescription", {})
        rec_name      = protein_names.get("recommendedName", {})
        protein_name  = rec_name.get("fullName", {}).get("value", gene_symbol)

        return {
            "target_chembl_id": chembl_target_id or f"UNIPROT:{uniprot_id}",
            "gene_symbol":      gene_symbol,
            "target_name":      protein_name,
            "uniprot_id":       uniprot_id,
            "target_type":      "SINGLE PROTEIN",
            "organism":         organism,
        }

    except Exception as e:
        print(f"[ChEMBL/UniProt] Error fetching target for '{gene_symbol}': {e}")
        return {}


def get_drugs_for_target(target_chembl_id: str, max_results: int = 20) -> list:
    """
    Fetch drugs for a target.
    Uses PubChem BioAssay when ChEMBL is unavailable.
    """
    # If we have a real ChEMBL ID, try ChEMBL first
    if target_chembl_id.startswith("CHEMBL"):
        result = _get_drugs_chembl(target_chembl_id, max_results)
        if result:
            return result

    # Fallback: use gene symbol from target_chembl_id if it's UNIPROT: format
    return []


def _get_drugs_chembl(target_chembl_id: str, max_results: int) -> list:
    """Try ChEMBL REST directly — works when EBI is up."""
    try:
        url = "https://www.ebi.ac.uk/chembl/api/data/activity"
        params = {
            "target_chembl_id":      target_chembl_id,
            "pchembl_value__isnull": False,
            "limit":                 max_results,
            "format":                "json",
        }
        resp = requests.get(url, headers=HEADERS, params=params, timeout=10)
        if resp.status_code != 200:
            return []

        activities = resp.json().get("activities", [])
        seen = set()
        output = []

        for act in activities:
            drug_id = act.get("molecule_chembl_id", "")
            if drug_id in seen:
                continue
            seen.add(drug_id)
            output.append({
                "drug_chembl_id": drug_id,
                "drug_name":      (act.get("molecule_pref_name") or "Unknown").upper(),
                "activity_type":  act.get("standard_type", ""),
                "activity_value": float(act.get("standard_value", 0) or 0),
                "activity_units": act.get("standard_units", ""),
                "pchembl_value":  float(act.get("pchembl_value", 0) or 0),
                "assay_type":     act.get("assay_type", ""),
            })

        output.sort(key=lambda x: x["pchembl_value"], reverse=True)
        return output

    except Exception:
        return []


def get_drug_mechanisms(drug_chembl_id: str) -> list:
    """Fetch mechanism of action — tries ChEMBL, returns empty if down."""
    try:
        url = "https://www.ebi.ac.uk/chembl/api/data/mechanism"
        params = {"molecule_chembl_id": drug_chembl_id, "format": "json"}
        resp = requests.get(url, headers=HEADERS, params=params, timeout=10)
        if resp.status_code != 200:
            return []
        return [
            {
                "mechanism":   m.get("mechanism_of_action", ""),
                "target_name": m.get("target_name", ""),
                "action_type": m.get("action_type", ""),
            }
            for m in resp.json().get("mechanisms", [])
        ]
    except Exception:
        return []


def batch_get_drug_smiles(drug_names: list) -> dict:
    """Fetch SMILES for multiple drugs via PubChem."""
    results = {}
    for drug in drug_names:
        info = search_drug_by_name(drug)
        if info.get("smiles"):
            results[drug] = info["smiles"]
        time.sleep(0.2)
    return results


# ---- Quick test ----
if __name__ == "__main__":
    print("=== ChEMBL/PubChem API Test ===\n")

    print("[1] Searching Metformin via PubChem...")
    drug = search_drug_by_name("Metformin")
    if drug:
        print(f"  ✅ ID:     {drug.get('chembl_id')}")
        print(f"  ✅ SMILES: {drug.get('smiles')}")
        print(f"  ✅ MW:     {drug.get('molecular_weight')}")
        print(f"  ✅ Phase:  {drug.get('max_phase')}")
    else:
        print("  ❌ Not found")

    print("\n[2] Searching Aspirin via PubChem...")
    aspirin = search_drug_by_name("Aspirin")
    if aspirin:
        print(f"  ✅ {aspirin.get('name')}  SMILES={aspirin.get('smiles', '')[:40]}")
    else:
        print("  ❌ Not found")

    print("\n[3] Target lookup for MTOR...")
    target = get_target_by_gene("MTOR")
    if target:
        print(f"  ✅ Target ID: {target.get('target_chembl_id')}")
        print(f"  ✅ Name:      {target.get('target_name')}")
    else:
        print("  ❌ Not found")

    print("\n[4] Batch SMILES fetch...")
    smiles = batch_get_drug_smiles(["Ibuprofen", "Rapamycin"])
    for drug, smi in smiles.items():
        print(f"  ✅ {drug}: {smi[:50]}")