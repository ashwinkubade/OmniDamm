# ============================================================
# OmniDamm — Streamlit Dashboard
# Run: streamlit run ui/app.py
# ============================================================

import streamlit as st
import sys, os
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Page config ──
st.set_page_config(
    page_title  = "OmniDamm",
    page_icon   = "🧬",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ──
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1rem;
        color: #888;
        margin-top: 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
    }
    .candidate-card {
        background: #1a1a2e;
        border-left: 4px solid #667eea;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 0.5rem;
    }
    .novel-card {
        border-left: 4px solid #f39c12;
    }
    .approved-badge {
        background: #27ae60;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
    }
    .novel-badge {
        background: #f39c12;
        color: white;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 0.75rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE
# ============================================================

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "running" not in st.session_state:
    st.session_state.running = False


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## 🧬 OmniDamm")
    st.markdown("*Disease-Agnostic Drug Repurposing & Discovery*")
    st.divider()

    st.markdown("### 🔬 Enter Disease")
    disease_input = st.text_input(
        "Disease name",
        placeholder="e.g. Alzheimer disease, Type 2 diabetes, ALS",
        label_visibility="collapsed",
    )

    example_diseases = [
        "Alzheimer disease",
        "Type 2 diabetes mellitus",
        "Parkinson disease",
        "Amyotrophic lateral sclerosis",
        "Tuberculosis",
        "Rheumatoid arthritis",
    ]
    selected = st.selectbox(
        "Or pick an example:",
        [""] + example_diseases,
        label_visibility="collapsed",
    )
    if selected:
        disease_input = selected

    run_btn = st.button(
        "🚀 Run OmniDamm Pipeline",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.running,
    )

    st.divider()
    st.markdown("### ⚙️ Settings")
    show_novel = st.checkbox("Show novel molecules", value=True)
    max_display = st.slider("Max candidates to show", 5, 20, 10)

    st.divider()
    st.markdown("### 📁 Load Previous Run")
    uploaded = st.file_uploader("Upload JSON report", type=["json"])


# ============================================================
# RUN PIPELINE
# ============================================================

def run_pipeline_cached(disease: str):
    """Run pipeline with progress updates."""
    from pipeline.graph import run_pipeline
    return run_pipeline(disease)


if run_btn and disease_input:
    st.session_state.running = True
    st.session_state.pipeline_result = None

    with st.spinner(f"🧬 Running OmniDamm for **{disease_input}**..."):
        progress = st.progress(0, text="Resolving disease...")

        try:
            # Run with progress simulation
            progress.progress(10, "Resolving disease...")
            import time

            # Import and run pipeline
            from pipeline.graph import build_pipeline
            from pipeline.state import initial_state

            pipeline = build_pipeline()
            state    = initial_state(disease_input)

            progress.progress(20, "Fetching multi-omics data...")
            result = pipeline.invoke(state)

            progress.progress(100, "Complete!")
            st.session_state.pipeline_result = result
            st.success(f"✅ Pipeline complete for **{disease_input}**!")

        except Exception as e:
            st.error(f"Pipeline error: {e}")
            import traceback
            st.code(traceback.format_exc())

    st.session_state.running = False
    st.rerun()

# Load from uploaded JSON
if uploaded:
    data = json.load(uploaded)
    st.session_state.pipeline_result = {
        "disease_ids":       {"canonical_name": data.get("disease", ""),
                              "opentargets_id": data.get("disease_id", "")},
        "data_richness":     data.get("data_richness", ""),
        "unified_candidates": data.get("candidates", []),
        "disease_signature": {},
        "raw_omics":         {},
        "literature_evidence": {},
    }


# ============================================================
# MAIN CONTENT
# ============================================================

result = st.session_state.pipeline_result

# ── Header ──
st.markdown('<p class="main-header">🧬 OmniDamm</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Disease-Agnostic Multi-Omics Drug Repurposing & Discovery</p>',
            unsafe_allow_html=True)

if result is None:
    # Landing page
    st.divider()
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🔬 Multi-Omics")
        st.markdown("Integrates genomics, transcriptomics, proteomics, and PPI networks")
    with col2:
        st.markdown("### 💊 Drug Repurposing")
        st.markdown("Finds existing approved drugs for disease targets via DGIdb")
    with col3:
        st.markdown("### 🧪 Drug Discovery")
        st.markdown("Designs novel molecules for undrugged targets using ChemBERTa")

    st.divider()
    st.markdown("### 👈 Enter a disease name in the sidebar to begin")
    st.stop()


# ── Extract data ──
disease_name   = result.get("disease_ids", {}).get("canonical_name", "Unknown")
data_richness  = result.get("data_richness", "")
candidates     = result.get("unified_candidates", [])
signature      = result.get("disease_signature", {})
raw_omics      = result.get("raw_omics", {})
evidence       = result.get("literature_evidence", {})
report_paths   = result.get("report_paths", {})

repurposed = [c for c in candidates if c.get("candidate_type") == "repurposed"]
novel      = [c for c in candidates if c.get("candidate_type") == "novel"]
if not show_novel:
    candidates = repurposed

st.divider()

# ── Top metrics ──
m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    st.metric("Disease", disease_name[:20])
with m2:
    richness_color = {"HIGH": "🟢", "MEDIUM": "🟡", "LOW": "🔴"}.get(data_richness, "⚪")
    st.metric("Data Richness", f"{richness_color} {data_richness}")
with m3:
    st.metric("Targets Found", len(signature.get("top_targets", [])))
with m4:
    st.metric("Repurposed Drugs", len(repurposed))
with m5:
    st.metric("Novel Molecules", len(novel))

st.divider()

# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯 Disease Summary",
    "💊 Drug Candidates",
    "🕸️ Knowledge Graph",
    "🧬 Omics Evidence",
    "📄 Reports",
])


# ── TAB 1: Disease Summary ──
with tab1:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown(f"### {disease_name}")
        disease_ids = result.get("disease_ids", {})
        st.markdown(f"**OpenTargets ID:** `{disease_ids.get('opentargets_id', 'N/A')}`")
        st.markdown(f"**MeSH ID:** `{disease_ids.get('mesh_id', 'N/A')}`")
        st.markdown(f"**Data Richness:** {data_richness}")

        st.divider()
        st.markdown("#### Omics Summary")
        genomics = raw_omics.get("genomics", [])
        transcriptomics = raw_omics.get("transcriptomics", [])
        proteomics = raw_omics.get("proteomics", {})
        ppi = raw_omics.get("ppi_network", {})

        omics_df = pd.DataFrame({
            "Layer": ["Genomics", "Transcriptomics", "Proteomics", "PPI Interactions"],
            "Count": [
                len(genomics),
                len(transcriptomics),
                len(proteomics),
                len(ppi.get("interactions", [])),
            ]
        })
        fig = px.bar(omics_df, x="Layer", y="Count",
                     color="Count", color_continuous_scale="Viridis",
                     title="Multi-Omics Data Coverage")
        fig.update_layout(showlegend=False, height=300,
                          plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("#### Top Disease Targets")
        top_targets  = signature.get("top_targets", [])
        target_scores = signature.get("target_scores", {})
        drugged      = set(signature.get("drugged_targets", []))
        undrugged    = set(signature.get("undrugged_targets", []))

        if top_targets:
            target_df = pd.DataFrame([
                {
                    "Gene":   gene,
                    "Score":  target_scores.get(gene, 0),
                    "Status": "Drugged" if gene in drugged else
                              "Undrugged" if gene in undrugged else "Other",
                }
                for gene in top_targets[:10]
            ])
            fig2 = px.bar(
                target_df, x="Score", y="Gene",
                orientation="h",
                color="Status",
                color_discrete_map={"Drugged": "#3498db", "Undrugged": "#e74c3c",
                                    "Other": "#95a5a6"},
                title="Target Omics Scores",
            )
            fig2.update_layout(height=380,
                               plot_bgcolor="rgba(0,0,0,0)",
                               paper_bgcolor="rgba(0,0,0,0)",
                               yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig2, use_container_width=True)

    # Pathways
    st.markdown("#### Top Biological Pathways")
    pathways = signature.get("top_pathways", [])
    if pathways:
        path_df = pd.DataFrame(pathways[:8])
        if "fdr" in path_df.columns:
            path_df["-log10(FDR)"] = path_df["fdr"].apply(
                lambda x: -__import__("math").log10(max(x, 1e-20))
            )
            fig3 = px.bar(
                path_df, x="-log10(FDR)", y="name",
                orientation="h",
                color="source",
                title="Pathway Enrichment (-log10 FDR)",
            )
            fig3.update_layout(height=350,
                               plot_bgcolor="rgba(0,0,0,0)",
                               paper_bgcolor="rgba(0,0,0,0)",
                               yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig3, use_container_width=True)


# ── TAB 2: Drug Candidates ──
with tab2:
    st.markdown(f"### Drug Candidates ({len(candidates)} total)")

    # Filter controls
    fcol1, fcol2, fcol3 = st.columns(3)
    with fcol1:
        type_filter = st.multiselect(
            "Type", ["repurposed", "novel"],
            default=["repurposed", "novel"],
        )
    with fcol2:
        min_score = st.slider("Min score", 0.0, 1.0, 0.0, 0.05)
    with fcol3:
        approved_only = st.checkbox("Approved drugs only", False)

    # Filter candidates
    filtered = [
        c for c in candidates[:max_display]
        if c.get("candidate_type", "") in type_filter
        and c.get("final_score", 0) >= min_score
        and (not approved_only or c.get("approved", False))
    ]

    if not filtered:
        st.info("No candidates match the current filters.")
    else:
        # Score chart
        chart_df = pd.DataFrame([
            {
                "Drug":  c.get("drug_name", c.get("name", ""))[:25],
                "Score": c.get("final_score", 0),
                "Type":  c.get("candidate_type", ""),
            }
            for c in filtered
        ])
        fig4 = px.bar(
            chart_df, x="Score", y="Drug",
            orientation="h",
            color="Type",
            color_discrete_map={"repurposed": "#3498db", "novel": "#f39c12"},
            title="Candidate Rankings",
        )
        fig4.update_layout(height=max(300, len(filtered) * 30),
                           plot_bgcolor="rgba(0,0,0,0)",
                           paper_bgcolor="rgba(0,0,0,0)",
                           yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig4, use_container_width=True)

        # Candidate cards
        st.markdown("### Candidate Details")
        for i, c in enumerate(filtered, 1):
            drug_name = c.get("drug_name", c.get("name", "Unknown"))
            ctype     = c.get("candidate_type", "")
            score     = c.get("final_score", 0)
            approved  = c.get("approved", False)
            targets   = ", ".join(c.get("targets_hit",
                                        [c.get("target_gene", "")])[:3])
            ev        = evidence.get(drug_name, {})
            papers    = ev.get("paper_count", 0)
            rationale = ev.get("rationale", c.get("literature_evidence", ""))

            card_class = "candidate-card" + (" novel-card" if ctype == "novel" else "")
            badge = ("novel-badge" if ctype == "novel" else "approved-badge") \
                    if (approved or ctype == "novel") else ""
            badge_text = "Novel" if ctype == "novel" else ("FDA Approved" if approved else "")

            with st.expander(
                f"#{i} {drug_name} — Score: {score:.4f}",
                expanded=(i <= 3)
            ):
                ec1, ec2, ec3, ec4 = st.columns(4)
                with ec1:
                    st.metric("Final Score", f"{score:.4f}")
                with ec2:
                    st.metric("Type", ctype.title())
                with ec3:
                    st.metric("Papers", papers)
                with ec4:
                    st.metric("Targets Hit", len(c.get("targets_hit", [])))

                st.markdown(f"**Targets:** {targets}")

                if c.get("smiles"):
                    st.code(c["smiles"], language=None)

                # Score breakdown
                bd = c.get("score_breakdown", {})
                if bd:
                    st.markdown("**Score Breakdown:**")
                    bd_df = pd.DataFrame([
                        {"Component": k.replace("_", " ").title(),
                         "Value": v}
                        for k, v in bd.items()
                    ])
                    fig_bd = px.bar(bd_df, x="Component", y="Value",
                                    color="Value",
                                    color_continuous_scale="Blues",
                                    range_y=[0, 1])
                    fig_bd.update_layout(height=200, showlegend=False,
                                         plot_bgcolor="rgba(0,0,0,0)",
                                         paper_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(
                        fig_bd,
                        use_container_width=True,
                        key=f"score_breakdown_{i}"
                    )

                if rationale:
                    st.markdown("**AI Scientific Rationale:**")
                    st.markdown(rationale)

                if ev.get("papers"):
                    st.markdown("**Supporting Papers:**")
                    for p in ev["papers"][:3]:
                        st.markdown(
                            f"- [{p.get('title', 'Paper')}]"
                            f"(https://pubmed.ncbi.nlm.nih.gov/{p.get('pmid', '')}) "
                            f"({p.get('year', '')})"
                        )


# ── TAB 3: Knowledge Graph ──
with tab3:
    st.markdown("### 🕸️ Interactive Knowledge Graph")

    graph_path = report_paths.get("graph_html", "")

    if graph_path and os.path.exists(graph_path):
        with open(graph_path, "r", encoding="utf-8") as f:
            graph_html = f.read()
        st.components.v1.html(graph_html, height=700, scrolling=True)

        # Graph stats
        G = result.get("knowledge_graph")
        if G is not None:
            gc1, gc2, gc3 = st.columns(3)
            with gc1:
                st.metric("Total Nodes", G.number_of_nodes())
            with gc2:
                st.metric("Total Edges", G.number_of_edges())
            with gc3:
                import networkx as nx
                st.metric("Graph Density", f"{nx.density(G):.4f}")

            # Node type breakdown
            node_types = {}
            for _, data in G.nodes(data=True):
                ntype = data.get("node_type", "unknown")
                node_types[ntype] = node_types.get(ntype, 0) + 1

            nt_df  = pd.DataFrame(
                [{"Type": k, "Count": v} for k, v in node_types.items()]
            )
            fig_nt = px.pie(nt_df, values="Count", names="Type",
                            title="Node Type Distribution",
                            color_discrete_sequence=px.colors.qualitative.Set2)
            st.plotly_chart(fig_nt, use_container_width=True)
    else:
        st.info("Knowledge graph will appear here after running the pipeline.")
        st.markdown("The graph connects:")
        st.markdown("- 🔴 Disease node")
        st.markdown("- 🔵 Gene/target nodes")
        st.markdown("- 🟢 Protein nodes")
        st.markdown("- 🟠 Drug candidate nodes")
        st.markdown("- ⚫ PubMed evidence nodes")


# ── TAB 4: Omics Evidence ──
with tab4:
    st.markdown("### 🧬 Multi-Omics Evidence Breakdown")

    genomics = raw_omics.get("genomics", [])
    transcriptomics = raw_omics.get("transcriptomics", [])
    proteomics = raw_omics.get("proteomics", {})

    if genomics:
        # Omics layers per gene
        top_genes = [g["gene_symbol"] for g in genomics[:15]]
        gen_map   = {g["gene_symbol"]: g.get("score", 0) for g in genomics}
        txn_map   = {t["gene_symbol"]: t.get("expression_score", 0)
                     for t in transcriptomics}
        pro_map   = {gene: (1.0 if p.get("druggable") else 0.3)
                     for gene, p in proteomics.items() if p.get("found")}

        omics_detail = pd.DataFrame([
            {
                "Gene":           gene,
                "Genomics":       gen_map.get(gene, 0),
                "Transcriptomics": txn_map.get(gene, 0),
                "Proteomics":     pro_map.get(gene, 0),
            }
            for gene in top_genes
        ])

        fig5 = px.bar(
            omics_detail.melt(id_vars="Gene",
                               var_name="Layer", value_name="Score"),
            x="Score", y="Gene",
            color="Layer",
            orientation="h",
            barmode="group",
            title="Omics Evidence Per Target Gene",
            color_discrete_map={
                "Genomics":       "#3498db",
                "Transcriptomics": "#2ecc71",
                "Proteomics":     "#e74c3c",
            }
        )
        fig5.update_layout(height=500,
                           plot_bgcolor="rgba(0,0,0,0)",
                           paper_bgcolor="rgba(0,0,0,0)",
                           yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig5, use_container_width=True)

        # Proteomics table
        st.markdown("#### Protein Druggability")
        prot_rows = []
        for gene in top_genes:
            p = proteomics.get(gene, {})
            if p.get("found"):
                prot_rows.append({
                    "Gene":        gene,
                    "Protein":     p.get("protein_name", "")[:40],
                    "Druggable":   "✅" if p.get("druggable") else "❌",
                    "Has Structure": "✅" if p.get("has_structure") else "❌",
                    "UniProt ID":  p.get("uniprot_id", ""),
                })
        if prot_rows:
            st.dataframe(pd.DataFrame(prot_rows), use_container_width=True)

        # PPI network
        ppi_interactions = raw_omics.get("ppi_network", {}).get("interactions", [])
        if ppi_interactions:
            st.markdown("#### Top PPI Interactions")
            ppi_df = pd.DataFrame(ppi_interactions[:20])
            if not ppi_df.empty:
                fig6 = px.scatter(
                    ppi_df, x="gene_a", y="gene_b",
                    size="score", color="score",
                    color_continuous_scale="Viridis",
                    title="Protein-Protein Interactions",
                )
                fig6.update_layout(height=400,
                                   plot_bgcolor="rgba(0,0,0,0)",
                                   paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("Run the pipeline to see omics evidence.")


# ── TAB 5: Reports ──
with tab5:
    st.markdown("### 📄 Download Reports")

    if report_paths:
        col_d1, col_d2, col_d3 = st.columns(3)

        # CSV download
        csv_path = report_paths.get("csv", "")
        if csv_path and os.path.exists(csv_path):
            with open(csv_path, "rb") as f:
                col_d1.download_button(
                    "📊 Download CSV",
                    f.read(),
                    file_name=os.path.basename(csv_path),
                    mime="text/csv",
                    use_container_width=True,
                )

        # Markdown download
        md_path = report_paths.get("markdown", "")
        if md_path and os.path.exists(md_path):
            with open(md_path, "rb") as f:
                col_d2.download_button(
                    "📝 Download Report (MD)",
                    f.read(),
                    file_name=os.path.basename(md_path),
                    mime="text/markdown",
                    use_container_width=True,
                )

        # JSON download
        json_path = report_paths.get("json", "")
        if json_path and os.path.exists(json_path):
            with open(json_path, "rb") as f:
                col_d3.download_button(
                    "🔧 Download JSON",
                    f.read(),
                    file_name=os.path.basename(json_path),
                    mime="application/json",
                    use_container_width=True,
                )

        # Show markdown report inline
        if md_path and os.path.exists(md_path):
            st.divider()
            st.markdown("### Full Report Preview")
            with open(md_path, "r", encoding="utf-8") as f:
                st.markdown(f.read())
    else:
        st.info("Reports will appear here after running the pipeline.")

    # Show candidates table
    if candidates:
        st.divider()
        st.markdown("### All Candidates Table")
        table_data = []
        for i, c in enumerate(candidates, 1):
            table_data.append({
                "Rank":    i,
                "Drug":    c.get("drug_name", c.get("name", ""))[:30],
                "Type":    c.get("candidate_type", ""),
                "Score":   round(c.get("final_score", 0), 4),
                "Targets": ", ".join(c.get("targets_hit",
                                           [c.get("target_gene", "")])[:2]),
                "Approved": "✅" if c.get("approved") else "❌",
                "Papers":  evidence.get(
                    c.get("drug_name", ""), {}
                ).get("paper_count", 0),
            })
        st.dataframe(pd.DataFrame(table_data), use_container_width=True,
                     hide_index=True)