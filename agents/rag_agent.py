# ============================================================
# OmniDamm — RAG Literature Agent
# Agent 4: Fetches PubMed evidence + generates AI rationales
# Pipeline: PubMed search → embed → FAISS → LLM rationale
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from apis.pubmed   import search_and_fetch, build_drug_disease_query
from ml.faiss_store import build_drug_evidence_index, retrieve_relevant
from config import API_KEYS, LLM_CONFIG, PIPELINE


# ============================================================
# PUBMED EVIDENCE FETCHING
# ============================================================

def fetch_pubmed_evidence(drug_name: str, disease_name: str,
                           max_papers: int = 10) -> list:
    """
    Fetch PubMed abstracts for a drug-disease pair.

    Returns:
        List of abstract dicts from pubmed.py
    """
    query = build_drug_disease_query(drug_name, disease_name)
    abstracts = search_and_fetch(query, max_results=max_papers)

    if not abstracts:
        # Try broader query
        broader = f"{drug_name} {disease_name}"
        abstracts = search_and_fetch(broader, max_results=max_papers // 2)

    return abstracts


def compute_literature_score(abstracts: list, drug_name: str,
                              disease_name: str, index, texts: list) -> float:
    """
    Compute literature evidence score for a drug-disease pair.

    Factors:
        paper_count:    how many PubMed papers found
        relevance:      avg FAISS similarity of top chunks
        recency_bonus:  papers from last 5 years weighted higher

    Returns float 0.0 - 1.0
    """
    if not abstracts:
        return 0.0

    # Paper count score (log-scaled, caps at ~20 papers)
    import math
    paper_score = min(math.log(len(abstracts) + 1) / math.log(21), 1.0)

    # Relevance score from FAISS
    relevance_score = 0.0
    if index is not None and texts:
        query   = f"{drug_name} mechanism {disease_name} treatment"
        results = retrieve_relevant(query, index, texts, top_k=3)
        if results:
            relevance_score = sum(r["score"] for r in results) / len(results)
            relevance_score = max(0.0, min(relevance_score, 1.0))

    # Recency bonus
    recent_count  = sum(1 for ab in abstracts if ab.get("year", 0) >= 2019)
    recency_bonus = min(recent_count / max(len(abstracts), 1), 1.0) * 0.2

    score = (paper_score * 0.4) + (relevance_score * 0.4) + recency_bonus
    return round(min(score, 1.0), 4)


# ============================================================
# LLM RATIONALE GENERATION
# ============================================================

def generate_rationale(drug_name: str, disease_name: str,
                        retrieved_chunks: list, drug_info: dict) -> str:
    """
    Generate AI scientific rationale using Groq LLM.

    Args:
        drug_name:        e.g. "Metformin"
        disease_name:     e.g. "Alzheimer disease"
        retrieved_chunks: Top relevant abstract chunks from FAISS
        drug_info:        Drug metadata (targets, mechanisms, etc.)

    Returns:
        String rationale (2-3 paragraphs)
    """
    groq_key = API_KEYS.get("groq", "")
    if not groq_key:
        return _template_rationale(drug_name, disease_name, drug_info)

    try:
        from langchain_groq import ChatGroq
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatGroq(
            api_key     = groq_key,
            model_name  = LLM_CONFIG["model"],
            temperature = LLM_CONFIG["temperature"],
            max_tokens  = LLM_CONFIG["max_tokens"],
        )

        evidence_text = "\n\n".join([
            f"[Paper {i+1}]: {chunk['text'][:300]}"
            for i, chunk in enumerate(retrieved_chunks[:5])
        ])

        targets_str   = ", ".join(drug_info.get("targets_hit", []))
        mechanisms_str = ", ".join(drug_info.get("interaction_types", []))

        system_msg = SystemMessage(content="""You are an expert biomedical scientist 
specializing in drug repurposing and computational pharmacology. 
Write concise, scientifically accurate rationales for drug repurposing candidates.
Be specific about mechanisms and cite evidence from the provided abstracts.""")

        human_msg = HumanMessage(content=f"""Write a scientific rationale (2-3 paragraphs) 
for why {drug_name} could be repurposed for {disease_name}.

Known targets in disease signature: {targets_str}
Interaction types: {mechanisms_str}
Clinical approval status: {'Approved' if drug_info.get('approved') else 'Investigational'}

Supporting PubMed evidence:
{evidence_text}

Focus on:
1. The molecular mechanism linking {drug_name} to {disease_name} targets
2. Evidence from the provided literature
3. Potential therapeutic benefit and any limitations""")

        response = llm.invoke([system_msg, human_msg])
        return response.content

    except Exception as e:
        print(f"[RAGAgent] LLM error for {drug_name}: {e}")
        return _template_rationale(drug_name, disease_name, drug_info)


def _template_rationale(drug_name: str, disease_name: str,
                          drug_info: dict) -> str:
    """
    Fallback template rationale when LLM is unavailable.
    Still informative — uses known drug/target data.
    """
    targets    = ", ".join(drug_info.get("targets_hit", ["unknown targets"]))
    mechanisms = ", ".join(drug_info.get("interaction_types", ["modulator"]))
    approved   = "FDA-approved" if drug_info.get("approved") else "investigational"
    score      = drug_info.get("repurposing_score", 0)

    return (
        f"{drug_name} is a {approved} compound with documented activity against "
        f"{targets} — key molecular targets in the {disease_name} disease signature. "
        f"The drug acts as a {mechanisms} on these targets, suggesting potential "
        f"therapeutic relevance.\n\n"
        f"Based on multi-omics evidence integration (repurposing score: {score:.3f}), "
        f"{drug_name} shows meaningful overlap with the {disease_name} molecular "
        f"landscape. The target genes {targets} were identified through combined "
        f"genomic association, transcriptomic expression, and proteomic druggability "
        f"analysis.\n\n"
        f"Further experimental validation is recommended to confirm therapeutic "
        f"efficacy in {disease_name} models."
    )


# ============================================================
# MASTER AGENT FUNCTION
# ============================================================

def run_rag_agent(state: dict) -> dict:
    """
    Master agent function called by LangGraph.

    For each drug candidate (repurposed + novel):
        1. Search PubMed
        2. Build FAISS index
        3. Retrieve relevant chunks
        4. Generate LLM rationale
        5. Compute literature score

    State in:
        state["repurposed_drugs"]:  candidates from repurposing agent
        state["novel_molecules"]:   candidates from discovery agent
        state["disease_ids"]:       disease info

    State out:
        state["literature_evidence"]: evidence per candidate
        state["repurposed_drugs"]:    updated with literature scores
        state["novel_molecules"]:     updated with literature scores
    """
    print("\n" + "="*55)
    print("  AGENT 4: RAG LITERATURE AGENT")
    print("="*55)

    disease_name      = state.get("disease_ids", {}).get("canonical_name", "")
    repurposed_drugs  = state.get("repurposed_drugs", [])
    novel_molecules   = state.get("novel_molecules", [])
    all_candidates    = repurposed_drugs + novel_molecules

    if not all_candidates:
        state["warnings"].append("RAGAgent: No candidates to process")
        return state

    if not disease_name:
        state["warnings"].append("RAGAgent: No disease name in state")
        return state

    print(f"[RAGAgent] Processing {len(all_candidates)} candidates for '{disease_name}'")

    literature_evidence = {}

    # Process top N candidates (RAG is slow — be selective)
    max_rag = min(len(all_candidates), 15)

    for i, candidate in enumerate(all_candidates[:max_rag]):
        drug_name = candidate.get("drug_name", candidate.get("name", ""))
        if not drug_name:
            continue

        print(f"[RAGAgent] ({i+1}/{max_rag}) Processing {drug_name}...")

        # ── Fetch PubMed abstracts ──
        abstracts = fetch_pubmed_evidence(
            drug_name, disease_name,
            max_papers=PIPELINE.get("rag_top_k", 5) * 2
        )

        # ── Build FAISS index ──
        index, texts, metadata = build_drug_evidence_index(
            drug_name, disease_name, abstracts
        )

        # ── Retrieve relevant chunks ──
        query   = f"{drug_name} mechanism treatment {disease_name}"
        chunks  = retrieve_relevant(query, index, texts,
                                    top_k=PIPELINE.get("rag_top_k", 5))

        # ── Compute literature score ──
        lit_score = compute_literature_score(
            abstracts, drug_name, disease_name, index, texts
        )

        # ── Generate rationale ──
        rationale = generate_rationale(
            drug_name, disease_name, chunks, candidate
        )

        # ── Store evidence ──
        evidence = {
            "drug_name":        drug_name,
            "paper_count":      len(abstracts),
            "literature_score": lit_score,
            "rationale":        rationale,
            "papers":           metadata[:5],
            "top_chunks":       chunks[:3],
        }
        literature_evidence[drug_name] = evidence

        # Update candidate with literature score
        candidate["literature_score"]  = lit_score
        candidate["literature_evidence"] = rationale

        # Add evidence nodes to knowledge graph
        G = state.get("knowledge_graph")
        if G is not None:
            from core.knowledge_graph import add_evidence_nodes
            add_evidence_nodes(G, {drug_name: evidence})

        time.sleep(0.3)  # Rate limit PubMed

    state["literature_evidence"] = literature_evidence

    # Summary
    avg_papers = sum(e["paper_count"] for e in literature_evidence.values())
    avg_papers = avg_papers / max(len(literature_evidence), 1)

    print(f"\n[RAGAgent] ✅ Complete:")
    print(f"  Candidates processed: {len(literature_evidence)}")
    print(f"  Avg papers per drug:  {avg_papers:.1f}")

    # Show top evidence
    sorted_ev = sorted(
        literature_evidence.items(),
        key=lambda x: x[1]["literature_score"],
        reverse=True
    )
    for drug, ev in sorted_ev[:3]:
        print(f"  {drug:25} papers={ev['paper_count']:3}  "
              f"lit_score={ev['literature_score']:.3f}")

    return state


# ---- Quick test ----
if __name__ == "__main__":
    print("=== RAG Literature Agent Test ===\n")

    mock_state = {
        "disease_ids": {
            "canonical_name": "Alzheimer disease",
            "opentargets_id": "MONDO_0004975",
        },
        "repurposed_drugs": [
            {
                "drug_name":        "DONEPEZIL",
                "targets_hit":      ["ACHE", "APOE"],
                "interaction_types": ["inhibitor"],
                "repurposing_score": 0.835,
                "approved":         True,
                "max_phase":        4,
            },
            {
                "drug_name":        "MEMANTINE HYDROCHLORIDE",
                "targets_hit":      ["GRIN1"],
                "interaction_types": ["antagonist"],
                "repurposing_score": 0.846,
                "approved":         True,
                "max_phase":        4,
            },
            {
                "drug_name":        "METFORMIN",
                "targets_hit":      ["CDK5"],
                "interaction_types": ["inhibitor"],
                "repurposing_score": 0.620,
                "approved":         True,
                "max_phase":        4,
            },
        ],
        "novel_molecules": [],
        "knowledge_graph": None,
        "errors":   [],
        "warnings": [],
    }

    result   = run_rag_agent(mock_state)
    evidence = result.get("literature_evidence", {})

    print(f"\n── Evidence Summary ──")
    for drug, ev in evidence.items():
        print(f"\n  {drug}")
        print(f"    Papers found:    {ev['paper_count']}")
        print(f"    Lit score:       {ev['literature_score']:.3f}")
        print(f"    Rationale preview: {ev['rationale'][:150]}...")