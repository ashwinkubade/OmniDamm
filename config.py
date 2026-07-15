# ============================================================
# OmniDamm — Central Configuration
# ============================================================
import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
API_KEYS = {
    "disgenet": "",        # https://www.disgenet.org/signup/
    "groq": os.getenv("GROQ_API_KEY", ""),            # https://console.groq.com
    "ncbi_email": os.getenv("NCBI_EMAIL", ""),  # Required by NCBI Entrez
}

# --- LLM Settings ---
LLM_CONFIG = {
    "model": "llama-3.3-70b-versatile",
    "temperature": 0.3,
    "max_tokens": 1024,
}

# --- Omics Integration Weights ---
OMICS_WEIGHTS = {
    "genomics": 0.40,
    "transcriptomics": 0.35,
    "proteomics": 0.25,
}

# --- Final Scoring Weights ---
SCORING_WEIGHTS = {
    "repurposed": {
        "omics_overlap": 0.35,
        "target_confidence": 0.30,
        "literature_score": 0.35,
    },
    "novel": {
        "omics_overlap": 0.30,
        "target_confidence": 0.25,
        "admet_score": 0.25,
        "literature_score": 0.20,
    }
}

# --- Data Richness Thresholds ---
DATA_RICHNESS = {
    "HIGH": 20,      # >20 genes in DisGeNET
    "MEDIUM": 5,     # 5-20 genes
    "LOW": 0,        # <5 genes → rare disease mode
}

# --- API Limits ---
API_LIMITS = {
    "disgenet_max_genes": 50,
    "disgenet_min_score": 0.3,
    "pubmed_max_abstracts": 10,
    "chembl_max_drugs": 20,
    "dgidb_max_drugs": 20,
    "string_min_score": 400,     # STRING interaction confidence (0-1000)
}

# --- Molecule Generation ---
MOL_CONFIG = {
    "num_candidates": 50,
    "admet_threshold": 0.5,
    "diversity_threshold": 0.4,
    "top_novel_per_target": 5,
}

# --- Output Paths ---
OUTPUT_PATHS = {
    "reports": "outputs/reports/",
    "graphs": "outputs/graphs/",
    "candidates": "outputs/candidates/",
}

# --- Pipeline Settings ---
PIPELINE = {
    "max_targets": 15,           # Top N targets to carry through pipeline
    "max_repurposed": 20,        # Top N repurposed drugs
    "max_novel_targets": 3,      # Max undrugged targets to design for
    "rag_top_k": 5,              # Top K chunks to retrieve from FAISS
}