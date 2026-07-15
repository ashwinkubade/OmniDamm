# ============================================================
# OmniDamm — RDKit Utilities
# Molecule validation, Lipinski filtering, fingerprints
# RDKit must be installed via conda: conda install -c conda-forge rdkit
# ============================================================

import sys, os
import warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress RDKit deprecation warnings
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')


def validate_smiles(smiles: str) -> bool:
    """Check if a SMILES string is chemically valid."""
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except Exception:
        return False


def lipinski_filter(smiles: str) -> bool:
    """
    Apply Lipinski Rule of Five filter.
    Drug-like molecules must satisfy at least 3/4 rules:
        MW   <= 500
        LogP <= 5
        HBD  <= 5
        HBA  <= 10
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False

        mw   = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        hbd  = Descriptors.NumHDonors(mol)
        hba  = Descriptors.NumHAcceptors(mol)

        violations = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
        return violations <= 1   # Allow max 1 violation

    except Exception:
        return False


def compute_morgan_fingerprint(smiles: str, radius: int = 2, nbits: int = 2048):
    """
    Compute Morgan (ECFP) fingerprint for a molecule.
    Used for Tanimoto similarity calculations.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nbits)

    except Exception:
        return None


def tanimoto_similarity(smiles_a: str, smiles_b: str) -> float:
    """Compute Tanimoto similarity between two SMILES strings."""
    try:
        from rdkit.DataStructs import TanimotoSimilarity

        fp_a = compute_morgan_fingerprint(smiles_a)
        fp_b = compute_morgan_fingerprint(smiles_b)

        if fp_a is None or fp_b is None:
            return 0.0
        return float(TanimotoSimilarity(fp_a, fp_b))

    except Exception:
        return 0.0


def get_mol_properties(smiles: str) -> dict:
    """
    Compute key molecular properties.

    Returns:
        {
            "mw": 342.4, "logp": 2.1, "hbd": 2, "hba": 5,
            "rotatable_bonds": 4, "aromatic_rings": 2,
            "tpsa": 87.6, "qed": 0.72
        }
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, QED

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}

        return {
            "mw":               round(Descriptors.MolWt(mol), 2),
            "logp":             round(Descriptors.MolLogP(mol), 2),
            "hbd":              Descriptors.NumHDonors(mol),
            "hba":              Descriptors.NumHAcceptors(mol),
            "rotatable_bonds":  Descriptors.NumRotatableBonds(mol),
            "aromatic_rings":   Descriptors.NumAromaticRings(mol),
            "tpsa":             round(Descriptors.TPSA(mol), 2),
            "qed":              round(QED.qed(mol), 4),
        }

    except Exception as e:
        print(f"[RDKit] Property error: {e}")
        return {}


def filter_and_validate(smiles_list: list) -> list:
    """
    Run full validation + Lipinski filter on a list of SMILES.
    Returns only valid, drug-like molecules.
    """
    valid = []
    for smiles in smiles_list:
        if validate_smiles(smiles) and lipinski_filter(smiles):
            valid.append(smiles)
    return valid


# ---- Quick test ----
if __name__ == "__main__":
    print("=== RDKit Utilities Test ===\n")

    test_mols = {
        "Metformin":   "CN(C)C(=N)NC(=N)N",
        "Aspirin":     "CC(=O)Oc1ccccc1C(=O)O",
        "Ibuprofen":   "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "Invalid":     "NOTASMILES!!!",
    }

    for name, smiles in test_mols.items():
        valid    = validate_smiles(smiles)
        lipinski = lipinski_filter(smiles) if valid else False
        props    = get_mol_properties(smiles) if valid else {}
        print(f"[{name}]")
        print(f"  Valid:    {valid}")
        print(f"  Lipinski: {lipinski}")
        if props:
            print(f"  MW={props.get('mw')}  LogP={props.get('logp')}  "
                  f"QED={props.get('qed')}")
        print()

    print("Tanimoto similarity (Aspirin vs Ibuprofen):")
    sim = tanimoto_similarity(
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O"
    )
    print(f"  {sim:.3f}")