# ============================================================
# OmniDamm — PubMed / NCBI Entrez API Client
# Fetches biomedical literature abstracts for RAG pipeline
# Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
# No API key needed (but set email in config for politeness)
# ============================================================

import requests
import time
import xml.etree.ElementTree as ET
from config import API_KEYS, API_LIMITS

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EMAIL = API_KEYS.get("ncbi_email", "omnidamm@example.com")


def search_pubmed(query: str, max_results: int = None) -> list:
    """
    Search PubMed and return a list of PMIDs.

    Args:
        query:       e.g. "Metformin AND Alzheimer Disease"
        max_results: Number of papers to retrieve

    Returns:
        ["12345678", "23456789", ...]
    """
    if max_results is None:
        max_results = API_LIMITS["pubmed_max_abstracts"]

    url = f"{BASE_URL}/esearch.fcgi"
    params = {
        "db":       "pubmed",
        "term":     query,
        "retmax":   max_results,
        "retmode":  "json",
        "email":    EMAIL,
        "sort":     "relevance",
    }

    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        pmids = data.get("esearchresult", {}).get("idlist", [])
        return pmids

    except Exception as e:
        print(f"[PubMed] Error searching '{query}': {e}")
        return []


def fetch_abstracts(pmids: list) -> list:
    """
    Fetch full abstracts for a list of PMIDs.

    Returns:
        [
            {
                "pmid": "12345678",
                "title": "Metformin reduces amyloid-beta...",
                "abstract": "Background: ...",
                "authors": ["Smith J", "Jones K"],
                "journal": "Nature Medicine",
                "year": 2023,
                "text": "title + abstract combined"  # For RAG embedding
            },
            ...
        ]
    """
    if not pmids:
        return []

    url = f"{BASE_URL}/efetch.fcgi"
    params = {
        "db":      "pubmed",
        "id":      ",".join(pmids),
        "rettype": "xml",
        "retmode": "xml",
        "email":   EMAIL,
    }

    try:
        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        return _parse_pubmed_xml(resp.text)

    except Exception as e:
        print(f"[PubMed] Error fetching abstracts: {e}")
        return []


def _parse_pubmed_xml(xml_text: str) -> list:
    """Parse PubMed XML response into structured abstract dicts."""
    results = []

    try:
        root = ET.fromstring(xml_text)

        for article in root.findall(".//PubmedArticle"):
            try:
                # PMID
                pmid_el = article.find(".//PMID")
                pmid = pmid_el.text if pmid_el is not None else ""

                # Title
                title_el = article.find(".//ArticleTitle")
                title = "".join(title_el.itertext()) if title_el is not None else ""

                # Abstract
                abstract_parts = article.findall(".//AbstractText")
                abstract = " ".join(
                    "".join(part.itertext()) for part in abstract_parts
                ).strip()

                # Authors
                authors = []
                for author in article.findall(".//Author"):
                    last = author.findtext("LastName", "")
                    initials = author.findtext("Initials", "")
                    if last:
                        authors.append(f"{last} {initials}".strip())

                # Journal
                journal_el = article.find(".//Journal/Title")
                journal = journal_el.text if journal_el is not None else ""

                # Year
                year_el = article.find(".//PubDate/Year")
                year = int(year_el.text) if year_el is not None else 0

                # Skip if no abstract
                if not abstract:
                    continue

                full_text = f"{title}. {abstract}"

                results.append({
                    "pmid":     pmid,
                    "title":    title,
                    "abstract": abstract,
                    "authors":  authors[:5],
                    "journal":  journal,
                    "year":     year,
                    "text":     full_text,  # Used for RAG embedding
                })

            except Exception:
                continue  # Skip malformed entries

    except ET.ParseError as e:
        print(f"[PubMed] XML parse error: {e}")

    return results


def search_and_fetch(query: str, max_results: int = None) -> list:
    """
    Convenience function: search PubMed + fetch abstracts in one call.

    Args:
        query: Search query e.g. "Metformin Alzheimer Disease"
        max_results: Max papers to retrieve

    Returns:
        List of abstract dicts (same as fetch_abstracts)
    """
    pmids = search_pubmed(query, max_results)
    if not pmids:
        return []

    time.sleep(0.3)  # NCBI rate limit politeness
    return fetch_abstracts(pmids)


def build_drug_disease_query(drug_name: str, disease_name: str) -> str:
    """
    Build an optimized PubMed query for drug-disease evidence.
    Uses MeSH-style boolean operators for better precision.
    """
    return f'"{drug_name}"[Title/Abstract] AND "{disease_name}"[Title/Abstract]'


def build_target_disease_query(gene_symbol: str, disease_name: str) -> str:
    """Build query for gene-disease literature."""
    return f'"{gene_symbol}"[Gene/Protein Name] AND "{disease_name}"[Title/Abstract]'


# ---- Quick test ----
if __name__ == "__main__":
    print("=== PubMed API Test ===\n")

    query = build_drug_disease_query("Metformin", "Alzheimer Disease")
    print(f"[1] Searching: {query}")
    pmids = search_pubmed(query, max_results=5)
    print(f"  Found {len(pmids)} papers: {pmids}")

    if pmids:
        print(f"\n[2] Fetching abstracts...")
        abstracts = fetch_abstracts(pmids[:3])
        for ab in abstracts:
            print(f"\n  PMID {ab['pmid']} ({ab['year']})")
            print(f"  Title: {ab['title'][:80]}...")
            print(f"  Abstract: {ab['abstract'][:150]}...")

    print("\n[3] Full search+fetch test...")
    results = search_and_fetch("Rapamycin Alzheimer Disease", max_results=3)
    print(f"  Retrieved {len(results)} papers with abstracts")