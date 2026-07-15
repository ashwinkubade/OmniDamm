# Debug script - run this: python apis/debug_pubchem.py
import requests

PUBCHEM_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

print("=== PubChem Raw Response Debug ===\n")

# Test 1: What keys does PubChem actually return?
print("[1] Raw property response for Metformin...")
url = f"{PUBCHEM_URL}/compound/name/Metformin/property/MolecularWeight,IsomericSMILES,CanonicalSMILES,MolecularFormula/JSON"
resp = requests.get(url, timeout=20)
print(f"  Status: {resp.status_code}")
print(f"  Raw JSON: {resp.text[:500]}")

print("\n[2] Trying CID directly for Metformin (CID=4091)...")
url2 = f"{PUBCHEM_URL}/compound/cid/4091/property/IsomericSMILES,CanonicalSMILES/JSON"
resp2 = requests.get(url2, timeout=20)
print(f"  Status: {resp2.status_code}")
print(f"  Raw JSON: {resp2.text[:300]}")

print("\n[3] Trying simpler single property...")
url3 = f"{PUBCHEM_URL}/compound/cid/4091/property/CanonicalSMILES/JSON"
resp3 = requests.get(url3, timeout=20)
print(f"  Status: {resp3.status_code}")
print(f"  Raw JSON: {resp3.text[:300]}")

print("\n[4] Trying SDF format for SMILES...")
url4 = f"{PUBCHEM_URL}/compound/name/Metformin/property/CanonicalSMILES/TXT"
resp4 = requests.get(url4, timeout=20)
print(f"  Status: {resp4.status_code}")
print(f"  SMILES txt: {resp4.text[:200]}")