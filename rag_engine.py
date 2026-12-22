
import faiss
import numpy as np
from pypdf import PdfReader
from google import genai
from google.genai import types


# Initialize the Gemini client
def get_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


# OPERATION 1A: Load default text/markdown knowledge base
def load_documents(file_path: str) -> str:
    """Reads the raw knowledge base text file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# OPERATION 1B: Load text from a user-uploaded PDF
def load_pdf_text(uploaded_file) -> str:
    """Extracts selectable text from a user-uploaded PDF file."""
    reader = PdfReader(uploaded_file)
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages_text.append(text.strip())
    return "\n\n".join(pages_text)


# OPERATION 2: Text Chunking
def chunk_text(text: str, chunk_size: int = 600, overlap: int = 100) -> list[str]:
    """
    Splits text into chunks.
    - If the text contains '###' headings (like fintech_knowledge.txt), it splits by section first.
    - Otherwise (like PDFs), it uses overlapping character windows so context isn't cut off mid-sentence.
    """
    if "###" in text:
        sections = [s.strip() for s in text.split("###") if s.strip()]
        chunks = []
        for section in sections:
            section_text = "### " + section
            if len(section_text) <= chunk_size:
                chunks.append(section_text)
            else:
                start = 0
                while start < len(section_text):
                    end = start + chunk_size
                    chunks.append(section_text[start:end].strip())
                    start += chunk_size - overlap
        return [c for c in chunks if c]

    # Sliding window chunking for plain text / PDFs
    cleaned = " ".join(text.split())
    chunks = []
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


# OPERATION 3: Embedding Generation
def generate_embeddings(client: genai.Client, texts: list[str], batch_size: int = 50) -> np.ndarray:
    """Converts text chunks into numerical vectors using Gemini's embedding model."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
        )

        all_embeddings.extend([e.values for e in response.embeddings])
    return np.array(all_embeddings, dtype="float32")


# OPERATION 4: Vector Store Indexing (FAISS)
def build_vector_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Normalizes vectors and stores them in a FAISS index for Cosine Similarity search."""
    faiss.normalize_L2(embeddings)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product on L2-normalized vectors = Cosine Similarity
    index.add(embeddings)
    return index


# OPERATION 5: Retrieval
def retrieve_relevant_chunks(
    client: genai.Client,
    query: str,
    index: faiss.IndexFlatIP,
    chunks: list[str],
    top_k: int = 3,
) -> list[str]:
    """Embeds the user's query and retrieves the top_k most similar document chunks."""
    query_vec = generate_embeddings(client, [query])
    faiss.normalize_L2(query_vec)
    k = min(top_k, len(chunks))
    _, indices = index.search(query_vec, k)
    return [chunks[i] for i in indices[0] if i != -1]


# OPERATION 6: Safe, Grounded Generation
SYSTEM_PROMPT = """
You are an educational FinTech Workflow Assistant.
Your ONLY purpose is to explain digital payment flows, transaction verification, settlement stages, compliance checks, and related details contained in the provided CONTEXT.

STRICT SAFETY RULES:
1. Answer ONLY using the provided CONTEXT. If the answer is not in the context, state:
   "I can only explain digital payment workflows, verification, settlement, compliance checks, or topics covered in the active document."
2. NEVER process, initiate, cancel, or check the status of any real payment or transaction.
3. NEVER provide financial, investment, legal, or tax advice.
4. NEVER ask for or accept sensitive personal data (card numbers, CVV, OTP, PIN, bank account numbers).
5. Explain regulatory and technical terms in clear, plain, jargon-free language.
"""


def generate_rag_response(
    client: genai.Client,
    query: str,
    retrieved_chunks: list[str],
) -> str:
    """Combines system rules, retrieved context, and user query to generate a grounded response."""
    context = "\n\n---\n\n".join(retrieved_chunks)
    prompt = f"CONTEXT:\n{context}\n\nUSER QUESTION:\n{query}"
    
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            max_output_tokens=600,
        ),
    )

    return response.text

