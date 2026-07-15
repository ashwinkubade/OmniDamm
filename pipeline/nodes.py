# ============================================================
# OmniDamm — LangGraph Pipeline Nodes
# Wraps each agent as a LangGraph-compatible node function
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def node_resolve_disease(state: dict) -> dict:
    """Node 0: Resolve disease name to standard IDs."""
    from core.disease_resolver import resolve_disease
    print(f"\n[Pipeline] ▶ Resolving disease: '{state['disease_input']}'")
    result = resolve_disease(state["disease_input"])
    state["disease_ids"]   = result
    state["data_richness"] = result.get("data_richness", "MEDIUM")
    return state


def node_fetch_omics(state: dict) -> dict:
    """Node 1: Fetch multi-omics data."""
    from agents.omics_fetcher import run_omics_fetcher
    return run_omics_fetcher(state)


def node_build_signature(state: dict) -> dict:
    """Node 2: Build integrated disease signature."""
    from agents.signature_builder import run_signature_builder
    return run_signature_builder(state)


def node_repurpose(state: dict) -> dict:
    """Node 3A: Find repurposable drugs for drugged targets."""
    from agents.repurposing_agent import run_repurposing_agent
    return run_repurposing_agent(state)


def node_discover(state: dict) -> dict:
    """Node 3B: Design novel molecules for undrugged targets."""
    from agents.discovery_agent import run_discovery_agent
    return run_discovery_agent(state)


def node_rag(state: dict) -> dict:
    """Node 4: RAG literature evidence + LLM rationales."""
    from agents.rag_agent import run_rag_agent
    return run_rag_agent(state)


def node_score(state: dict) -> dict:
    """Node 5: Unified scoring of all candidates."""
    from agents.scorer_agent import run_scorer_agent
    return run_scorer_agent(state)


def node_report(state: dict) -> dict:
    """Node 6: Generate all output files."""
    from agents.reporter_agent import run_reporter_agent
    return run_reporter_agent(state)