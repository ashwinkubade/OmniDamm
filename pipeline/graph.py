# ============================================================
# OmniDamm — LangGraph Pipeline Definition
# Connects all agents into a single executable pipeline
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph import StateGraph, END
from pipeline.state import OmniDammState, initial_state
from pipeline.nodes import (
    node_resolve_disease,
    node_fetch_omics,
    node_build_signature,
    node_repurpose,
    node_discover,
    node_rag,
    node_score,
    node_report,
)


def build_pipeline():
    """
    Build and compile the full OmniDamm LangGraph pipeline.

    Flow:
        resolve_disease
              ↓
         fetch_omics
              ↓
        build_signature
              ↓
        repurpose + discover (sequential — parallel in future)
              ↓
             rag
              ↓
            score
              ↓
            report
              ↓
             END

    Returns: Compiled LangGraph pipeline
    """
    graph = StateGraph(dict)

    # ── Register all nodes ──
    graph.add_node("resolve_disease", node_resolve_disease)
    graph.add_node("fetch_omics",     node_fetch_omics)
    graph.add_node("build_signature", node_build_signature)
    graph.add_node("repurpose",       node_repurpose)
    graph.add_node("discover",        node_discover)
    graph.add_node("rag",             node_rag)
    graph.add_node("score",           node_score)
    graph.add_node("report",          node_report)

    # ── Define flow ──
    graph.set_entry_point("resolve_disease")
    graph.add_edge("resolve_disease", "fetch_omics")
    graph.add_edge("fetch_omics",     "build_signature")
    graph.add_edge("build_signature", "repurpose")
    graph.add_edge("repurpose",       "discover")
    graph.add_edge("discover",        "rag")
    graph.add_edge("rag",             "score")
    graph.add_edge("score",           "report")
    graph.add_edge("report",          END)

    return graph.compile()


def run_pipeline(disease_input: str) -> dict:
    """
    Run the full OmniDamm pipeline for a disease.

    Args:
        disease_input: Any disease name e.g. "Alzheimer's disease"

    Returns:
        Final state dict with all results
    """
    pipeline = build_pipeline()
    state    = initial_state(disease_input)

    print("\n" + "🧬 " * 25)
    print("   OmniDamm — Disease-Agnostic Drug Repurposing & Discovery")
    print("🧬 " * 25)
    print(f"\n   Disease: {disease_input}")
    print("   Starting pipeline...\n")

    final_state = pipeline.invoke(state)

    # ── Final summary ──
    candidates = final_state.get("unified_candidates", [])
    errors     = final_state.get("errors", [])
    warnings   = final_state.get("warnings", [])

    print("\n" + "="*55)
    print("   OMNIDAMM PIPELINE COMPLETE")
    print("="*55)

    if candidates:
        print(f"\n   Top 5 Drug Candidates for {disease_input}:")
        print(f"   {'Rank':<5} {'Drug':<30} {'Type':<12} {'Score'}")
        print(f"   {'─'*55}")
        for i, c in enumerate(candidates[:5], 1):
            name  = c.get("drug_name", c.get("name", ""))[:28]
            ctype = c.get("candidate_type", "")
            score = c.get("final_score", 0)
            print(f"   {i:<5} {name:<30} {ctype:<12} {score:.4f}")

    report_paths = final_state.get("report_paths", {})
    if report_paths:
        print(f"\n   Output files:")
        for k, v in report_paths.items():
            if v:
                print(f"   {k:<12} → {v}")

    if errors:
        print(f"\n   ⚠ Errors: {errors}")
    if warnings:
        print(f"   ℹ Warnings: {warnings}")

    print()
    return final_state