import streamlit as st

from dashboard import ui
from medpredict.genai.llm import LLMClient
from medpredict.genai.rag import DEFAULT_QUERIES, KnowledgeBase, MedicalRAG

ui.page_header("PubMed evidence (RAG)", "Retrieval-augmented answers grounded in PubMed abstracts — hybrid BM25 + TF-IDF retrieval, cited by PMID.", ":material/menu_book:")


@st.cache_resource
def kb() -> KnowledgeBase:
    return KnowledgeBase()


base = kb()
llm_on = LLMClient().available
m = st.columns(3)
m[0].metric("Articles indexed", f"{len(base.articles):,}")
m[1].metric("Chunks", f"{len(base.chunks):,}")
m[2].metric("Generator", "Claude (streaming)" if llm_on else "Extractive (offline)")

with st.expander("Build / extend the knowledge base from PubMed", expanded=not base.articles, icon=":material/database:"):
    queries = st.text_area("PubMed queries (one per line)", "\n".join(DEFAULT_QUERIES), height=180)
    per = st.slider("Articles per query", 5, 100, 25)
    if st.button("Fetch from PubMed (NCBI E-utilities)", icon=":material/cloud_download:"):
        with st.spinner("Searching and fetching abstracts…"):
            try:
                added = base.build_from_pubmed([q for q in queries.splitlines() if q.strip()], per)
                st.success(f"Added {added} articles.")
                st.rerun()
            except Exception as exc:
                st.error(f"PubMed request failed: {exc}")

q = st.chat_input("Ask a biomedical question, e.g. 'Which ML models best predict incident type 2 diabetes?'")
if q:
    st.session_state.rag_q = q
question = st.session_state.get("rag_q")
if question and base.chunks:
    with st.chat_message("user"):
        st.write(question)
    rag = MedicalRAG(base)
    stream, sources, offline = rag.stream(question, k=6)
    with st.chat_message("assistant", avatar=":material/menu_book:"):
        st.write_stream(stream)
    st.markdown("##### Sources")
    for s in sources:
        with st.container(border=True):
            st.markdown(f"**[{s['title']}]({s['url']})**  \n{s['journal']} · {s['year']} · PMID {s['pmid']} · relevance {s['score']:.3f}")
            st.caption(s["excerpt"] + "…")
elif question:
    st.warning("Build the knowledge base first.")
