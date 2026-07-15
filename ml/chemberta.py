# ============================================================
# OmniDamm — ChemBERTa Molecule Generator
# Generates novel SMILES candidates for undrugged targets
# Uses ChemBERTa-zinc-base-v1 (same as MolAgent)
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
import torch
from utils.rdkit_utils import validate_smiles

_tokenizer = None
_model     = None


def load_chemberta():
    """Load ChemBERTa tokenizer and model."""
    global _tokenizer, _model

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    from transformers import AutoTokenizer, AutoModelForMaskedLM

    model_name = "seyonec/ChemBERTa-zinc-base-v1"
    print(f"[ChemBERTa] Loading {model_name}...")

    _tokenizer = AutoTokenizer.from_pretrained(model_name)
    _model     = AutoModelForMaskedLM.from_pretrained(model_name)
    _model.eval()

    print(f"[ChemBERTa] ✅ Model loaded")
    return _tokenizer, _model


def generate_from_seed(seed_smiles: str, n_variants: int = 10,
                        mask_ratio: float = 0.15) -> list:
    """
    Generate molecule variants by masking tokens in seed SMILES
    and predicting replacements with ChemBERTa.

    Args:
        seed_smiles:  Starting SMILES string
        n_variants:   Number of variants to generate
        mask_ratio:   Fraction of tokens to mask

    Returns:
        List of generated SMILES strings
    """
    tokenizer, model = load_chemberta()
    generated = []

    for _ in range(n_variants * 3):  # Generate extra to account for invalids
        try:
            tokens = tokenizer.tokenize(seed_smiles)
            if len(tokens) < 3:
                continue

            # Randomly mask tokens
            n_mask    = max(1, int(len(tokens) * mask_ratio))
            mask_idxs = random.sample(range(len(tokens)), n_mask)

            masked_tokens = tokens.copy()
            for idx in mask_idxs:
                masked_tokens[idx] = tokenizer.mask_token

            masked_smiles = tokenizer.convert_tokens_to_string(masked_tokens)

            # Encode and predict
            inputs = tokenizer(
                masked_smiles,
                return_tensors="pt",
                truncation=True,
                max_length=512,
            )

            with torch.no_grad():
                outputs = model(**inputs)
                logits  = outputs.logits

            # Fill in masked positions with top predictions
            input_ids   = inputs["input_ids"][0]
            output_ids  = input_ids.clone()
            mask_token_id = tokenizer.mask_token_id

            mask_positions = (input_ids == mask_token_id).nonzero(as_tuple=True)[0]
            for pos in mask_positions:
                top_token = logits[0, pos].argmax().item()
                output_ids[pos] = top_token

            new_smiles = tokenizer.decode(
                output_ids,
                skip_special_tokens=True
            ).replace(" ", "")

            if new_smiles and new_smiles != seed_smiles:
                generated.append(new_smiles)

            if len(generated) >= n_variants:
                break

        except Exception:
            continue

    return generated[:n_variants]


def generate_molecules(seed_smiles_list: list, n_total: int = 50) -> list:
    """
    Generate novel molecules from a list of seed SMILES.
    Distributes generation across all seeds.

    Args:
        seed_smiles_list: List of seed SMILES strings
        n_total:          Total molecules to generate

    Returns:
        List of generated SMILES strings
    """
    if not seed_smiles_list:
        # Use generic drug-like seeds if no seeds available
        seed_smiles_list = _get_generic_seeds()

    n_per_seed = max(1, n_total // len(seed_smiles_list))
    all_generated = []

    for seed in seed_smiles_list[:5]:  # Use max 5 seeds
        if not validate_smiles(seed):
            continue
        variants = generate_from_seed(seed, n_variants=n_per_seed)
        all_generated.extend(variants)
        print(f"[ChemBERTa] Generated {len(variants)} variants from seed: {seed[:30]}...")

    return all_generated[:n_total]


def _get_generic_seeds() -> list:
    """
    Generic drug-like seed SMILES when no target-specific seeds available.
    Covers common drug scaffolds.
    """
    return [
        "c1ccc(cc1)NC(=O)c2cccc(c2)F",          # Benzamide scaffold
        "CC(=O)Nc1ccc(cc1)O",                    # Paracetamol-like
        "c1cnc(nc1)N2CCOCC2",                    # Pyrimidine-piperazine
        "CC1=CC(=C(C=C1)NC2=NC=CC(=N2)N)C",     # Kinase inhibitor-like
        "O=C(O)c1ccccc1NC(=O)c2ccc(cc2)Cl",     # NSAID-like scaffold
    ]


# ---- Quick test ----
if __name__ == "__main__":
    print("=== ChemBERTa Generator Test ===\n")

    seeds = [
        "CC(=O)Oc1ccccc1C(=O)O",   # Aspirin
        "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # Ibuprofen
    ]

    print(f"[1] Generating molecules from {len(seeds)} seeds...")
    generated = generate_molecules(seeds, n_total=10)
    print(f"  Generated: {len(generated)} molecules")

    from utils.rdkit_utils import validate_smiles, lipinski_filter
    valid = [s for s in generated if validate_smiles(s)]
    drug_like = [s for s in valid if lipinski_filter(s)]

    print(f"  Valid SMILES:  {len(valid)}/{len(generated)}")
    print(f"  Drug-like:     {len(drug_like)}/{len(valid)}")
    for s in drug_like[:3]:
        print(f"  {s[:60]}")