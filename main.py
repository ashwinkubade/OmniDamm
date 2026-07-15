# ============================================================
# OmniDamm — Main Entry Point
# Usage: python main.py
#    or: python main.py "Type 2 diabetes"
# ============================================================

import sys
import os


def main():
    # Get disease from CLI arg or prompt user
    if len(sys.argv) > 1:
        disease_input = " ".join(sys.argv[1:])
    else:
        print("\n" + "="*55)
        print("   OmniDamm — Drug Repurposing & Discovery Engine")
        print("="*55)
        disease_input = input("\n   Enter disease name: ").strip()
        if not disease_input:
            disease_input = "Alzheimer disease"

    from pipeline.graph import run_pipeline
    final_state = run_pipeline(disease_input)
    return final_state


if __name__ == "__main__":
    main()