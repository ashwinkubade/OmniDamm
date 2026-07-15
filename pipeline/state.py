# ============================================================
# OmniDamm — Pipeline State Schema
# Central state object passed between all LangGraph nodes
# ============================================================

from typing import TypedDict, List, Dict, Any, Optional


class OmniDammState(TypedDict):
    # ── Input ──
    disease_input:       str            # Raw user input

    # ── Stage 0: Disease Resolver ──
    disease_ids:         dict           # Canonical IDs across databases
    data_richness:       str            # HIGH / MEDIUM / LOW

    # ── Stage 1: Omics Fetcher ──
    raw_omics:           dict           # {genomics, transcriptomics, proteomics, ppi}

    # ── Stage 2: Signature Builder ──
    disease_signature:   dict           # Ranked targets + scores + classifications

    # ── Stage 3A: Repurposing Agent ──
    repurposed_drugs:    list           # Existing drugs for drugged targets

    # ── Stage 3B: Discovery Agent ──
    novel_molecules:     list           # New molecules for undrugged targets

    # ── Stage 4: RAG Agent ──
    literature_evidence: dict           # PubMed evidence per candidate

    # ── Stage 5: Scorer Agent ──
    unified_candidates:  list           # All candidates ranked together

    # ── Stage 6: Knowledge Graph ──
    knowledge_graph:     Any            # NetworkX graph object

    # ── Stage 7: Reporter ──
    report_paths:        dict           # Output file paths

    # ── Meta ──
    errors:              list           # Non-fatal errors
    warnings:            list           # Warnings


def initial_state(disease_input: str) -> OmniDammState:
    """Create a fresh initial state for a new pipeline run."""
    return {
        "disease_input":      disease_input,
        "disease_ids":        {},
        "data_richness":      "MEDIUM",
        "raw_omics":          {},
        "disease_signature":  {},
        "repurposed_drugs":   [],
        "novel_molecules":    [],
        "literature_evidence": {},
        "unified_candidates": [],
        "knowledge_graph":    None,
        "report_paths":       {},
        "errors":             [],
        "warnings":           [],
    }
    
    