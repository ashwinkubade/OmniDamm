# 🧬 OmniDamm
### AI-Powered Disease-Agnostic Drug Repurposing & Novel Molecule Discovery Platform

<p align="center">

![Python](https://img.shields.io/badge/Python-3.11-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-green)
![Bioinformatics](https://img.shields.io/badge/Bioinformatics-AI-success)
![LLM](https://img.shields.io/badge/LLM-Groq-orange)
![License](https://img.shields.io/badge/License-MIT-blue)

</p>

---

## Overview

OmniDamm is an **AI-powered bioinformatics platform** for **disease-agnostic drug repurposing and novel molecule discovery**.

Unlike traditional drug discovery pipelines that focus on a single database or omics layer, OmniDamm integrates **genomics, transcriptomics, proteomics, pathway analysis, protein interaction networks, literature mining, AI reasoning, and molecular design** into a unified multi-agent workflow.

The platform automatically identifies disease-associated targets, prioritizes therapeutic genes, recommends repurposable drugs, designs novel drug-like molecules for undrugged targets, retrieves supporting biomedical literature, and generates an interpretable report through an interactive Streamlit dashboard.

---

# Dashboard

## Home

![Dashboard](screenshot/dashboard_home.png)

---

## Omics Evidence

![Omics](screenshot/omics_evidence.png)

---

## Knowledge Graph

![Knowledge Graph](screenshot/knowledge_graph.png)

---

## Drug Candidates

![Candidates](screenshot/candidate.png)

---

## Report

![Report](screenshot/report_final.png)

---

# Key Features

- Disease-agnostic drug discovery pipeline
- Multi-omics integration
- Automated disease resolution
- AI-powered target prioritization
- Drug repurposing engine
- Novel molecule generation using ChemBERTa
- ADMET evaluation
- Structural diversity filtering
- PubMed literature retrieval
- RAG evidence retrieval using FAISS
- Knowledge Graph generation
- Interactive Streamlit dashboard
- Automated CSV report generation

---

# System Architecture

```
                User Disease
                     │
                     ▼
          Disease Resolver
                     │
                     ▼
            Multi-Omics Fetcher
      ┌──────────┬──────────┬──────────┐
      │          │          │          │
 Genomics   Transcriptomics Proteomics PPI
      │          │          │          │
      └──────────┴──────────┴──────────┘
                     │
                     ▼
          Disease Signature Builder
                     │
        ┌────────────┴────────────┐
        ▼                         ▼
 Drug Repurposing Agent     Discovery Agent
        │                         │
 Existing Drugs         Novel Molecule Generation
        │                         │
        └────────────┬────────────┘
                     ▼
               RAG Literature
                     ▼
               Unified Scoring
                     ▼
            Knowledge Graph
                     ▼
          Interactive Dashboard
```

---

# AI Multi-Agent Pipeline

### Agent 1 — Disease Resolver

- Resolves disease names
- Maps synonyms
- Retrieves EFO and MeSH IDs
- Assesses data richness

---

### Agent 2 — Omics Fetcher

Collects

- Disease genes
- Target proteins
- Protein interaction network
- Pathways
- Transcriptomic evidence

using

- OpenTargets
- DisGeNET
- STRING
- UniProt

---

### Agent 3 — Disease Signature Builder

Integrates

- genomics
- transcriptomics
- proteomics

into a unified disease signature and classifies

- drugged targets
- undrugged targets

---

### Agent 4 — Drug Repurposing Agent

Searches

- DGIdb
- ChEMBL
- PubChem

Ranks drugs based on

- target overlap
- omics evidence
- clinical evidence
- literature evidence

---

### Agent 5 — Drug Discovery Agent

For undrugged targets

- generates novel molecules
- validates SMILES
- Lipinski filtering
- diversity filtering
- ADMET scoring
- novelty check

using

- ChemBERTa
- RDKit
- PubChem

---

### Agent 6 — RAG Agent

Retrieves supporting biomedical evidence

using

- PubMed
- FAISS
- Sentence Transformers
- Groq LLM

---

### Agent 7 — Scorer Agent

Ranks

- Repurposed drugs
- Novel molecules

using a weighted AI scoring framework.

---

### Agent 8 — Reporter Agent

Generates

- CSV reports
- Knowledge Graph
- Dashboard outputs

---

# Data Sources

| Database | Purpose |
|-----------|----------|
| OpenTargets | Disease-target associations |
| DisGeNET | Disease genes |
| STRING | Protein interactions |
| UniProt | Protein annotations |
| DGIdb | Drug-gene interactions |
| ChEMBL | Drug metadata |
| PubChem | Molecular structures |
| PubMed | Literature evidence |

---

# Machine Learning Components

- LangGraph
- ChemBERTa
- Sentence Transformers
- FAISS
- RDKit
- ADMET Scoring
- Cosine Similarity
- Molecular Fingerprints
- Tanimoto Similarity

---

# Technologies

### AI

- LangGraph
- Groq LLM
- ChemBERTa
- Sentence Transformers

### Bioinformatics

- OpenTargets
- DisGeNET
- STRING
- UniProt
- DGIdb
- PubChem
- ChEMBL
- PubMed

### Molecular Modeling

- RDKit

### Backend

- Python

### Frontend

- Streamlit
- Plotly

---

# Folder Structure

```
OmniDamm/

agents/
apis/
core/
pipeline/
ml/
models/
utils/
ui/

main.py
config.py
requirements.txt
README.md
```

---

# Installation

```bash
git clone https://github.com/ashwinkubade/OmniDamm.git

cd OmniDamm
```

Create environment

```bash
conda create -n OmniDamm python=3.11

conda activate OmniDamm
```

Install dependencies

```bash
pip install -r requirements.txt
```

Create `.env`

```env
GROQ_API_KEY=YOUR_KEY
NCBI_EMAIL=YOUR_EMAIL
NCBI_API_KEY=YOUR_KEY
```

Run

```bash
streamlit run ui/app.py
```

---

# Example Workflow

```
Disease
↓

Disease Resolver

↓

Omics Integration

↓

Target Ranking

↓

Drug Repurposing

↓

Novel Molecule Design

↓

Literature Retrieval

↓

Knowledge Graph

↓

Final Candidate Ranking

↓

Interactive Dashboard
```

---

# Future Improvements

- Molecular Docking
- AlphaFold Integration
- Clinical Trial Mining
- Multi-Disease Batch Processing
- Mutation-specific Drug Discovery
- GNN-based Target Prioritization
- Protein Structure Prediction
- Explainable AI

---

# Author

**Ashwin Kubade**

M.Tech Bioinformatics

Indian Institute of Information Technology Allahabad

---

# Acknowledgements

OpenTargets

DisGeNET

STRING

DGIdb

UniProt

PubChem

PubMed

ChEMBL

Groq

LangGraph

RDKit

ChemBERTa

Sentence Transformers

---

