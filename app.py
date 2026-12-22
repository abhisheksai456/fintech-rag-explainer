import os
import streamlit as st
from dotenv import load_dotenv
from rag_engine import (
    get_client,
    load_documents,
    load_pdf_text,
    chunk_text,
    generate_embeddings,
    build_vector_index,
    retrieve_relevant_chunks,
    generate_rag_response,
)

load_dotenv()

st.set_page_config(
    page_title="FinTech Flow Explainer",
    page_icon="💳",
    layout="centered",
)

# Read API Key securely (supports both local .env and Streamlit Community Cloud secrets)
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None

if not api_key:
    st.error("GEMINI_API_KEY not found. Add it to your `.env` file or Streamlit Cloud Secrets.")
    st.stop()

client = get_client(api_key)


# Cache the default knowledge base so it is embedded only once at startup
@st.cache_resource(show_spinner="Initializing default FinTech Knowledge Base...")
def initialize_default_rag():
    raw_text = load_documents("data/fintech_knowledge.txt")
    chunks = chunk_text(raw_text, chunk_size=600, overlap=100)
    embeddings = generate_embeddings(client, chunks)
    index = build_vector_index(embeddings)
    return chunks, index


# Sidebar
with st.sidebar:
    st.title("ℹ️ About")
    st.info(
        "This AI assistant explains **digital payment workflows** and **compliance terminology** "
        "using Retrieval-Augmented Generation (RAG), FAISS, and Gemini Flash."
    )
    st.warning(
        "**Safety Guardrail:** This bot does **not** process payments, access accounts, or provide financial advice."
    )

    st.divider()
    st.subheader("📄 Optional: Upload PDF")
    uploaded_pdf = st.file_uploader(
        "Upload a FinTech / compliance PDF to query it instead",
        type=["pdf"],
    )

    st.divider()
    st.subheader("Tested Sample Queries")
    sample_queries = [
        "Explain digital payment process",
        "What are compliance checks?",
        "Explain settlement stages",
        "What is transaction verification?",
    ]
    for q in sample_queries:
        if st.button(q, use_container_width=True):
            st.session_state["prefill_query"] = q

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Decide active knowledge base (Uploaded PDF vs. Default Knowledge Base)
if uploaded_pdf is not None:
    pdf_key = f"{uploaded_pdf.name}_{uploaded_pdf.size}"
    if st.session_state.get("active_pdf_key") != pdf_key:
        with st.spinner(f"Reading and indexing {uploaded_pdf.name}..."):
            pdf_text = load_pdf_text(uploaded_pdf)
            if not pdf_text.strip():
                st.error(
                    "Could not extract text from this PDF. Please upload a text-based PDF (not a scanned image)."
                )
                st.stop()
            pdf_chunks = chunk_text(pdf_text, chunk_size=600, overlap=100)
            pdf_embeddings = generate_embeddings(client, pdf_chunks)
            pdf_index = build_vector_index(pdf_embeddings)
            st.session_state["active_pdf_key"] = pdf_key
            st.session_state["pdf_chunks"] = pdf_chunks
            st.session_state["pdf_index"] = pdf_index

    chunks = st.session_state["pdf_chunks"]
    index = st.session_state["pdf_index"]
    active_source_label = f"Uploaded PDF: `{uploaded_pdf.name}` ({len(chunks)} chunks)"
else:
    chunks, index = initialize_default_rag()
    active_source_label = f"Default Knowledge Base: `fintech_knowledge.txt` ({len(chunks)} chunks)"

# Main UI
st.title("💳 FinTech Payment Workflow Explainer")
st.caption(f"Powered by RAG (FAISS + Gemini Embeddings) & Gemini Flash | **Source:** {active_source_label}")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("View Retrieved RAG Context"):
                for i, src in enumerate(msg["sources"], 1):
                    st.markdown(f"**Chunk {i}:**\n{src}")

# Accept user query from chat box or sidebar button
user_query = st.chat_input("Ask about digital payments, verification, settlement, or compliance...")
if "prefill_query" in st.session_state:
    user_query = st.session_state.pop("prefill_query")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base & generating explanation..."):
            retrieved = retrieve_relevant_chunks(client, user_query, index, chunks, top_k=3)
            answer = generate_rag_response(client, user_query, retrieved)
            st.markdown(answer)
            with st.expander("View Retrieved RAG Context"):
                for i, src in enumerate(retrieved, 1):
                    st.markdown(f"**Chunk {i}:**\n{src}")

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": retrieved,
    })
