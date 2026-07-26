import os
import ollama
import chromadb

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# -----------------------------
# Configuration
# -----------------------------

PDF_FILE = "documents/ai-interview-questions-intellipaat.pdf"

MODEL_NAME = "qwen2.5:3b"

EMBED_MODEL = "all-MiniLM-L6-v2"

# -----------------------------
# Load PDF
# -----------------------------

reader = PdfReader(PDF_FILE)

text = ""

for page in reader.pages:
    page_text = page.extract_text()
    if page_text:
        text += page_text + "\n"

print("PDF Loaded")

# -----------------------------
# Split into chunks
# -----------------------------

chunk_size = 500

chunks = []

for i in range(0, len(text), chunk_size):
    chunks.append(text[i:i + chunk_size])

print(f"Created {len(chunks)} chunks")

# -----------------------------
# Create Embeddings
# -----------------------------

embedder = SentenceTransformer(EMBED_MODEL)

embeddings = embedder.encode(chunks).tolist()

print("Embeddings Created")

# -----------------------------
# Create Chroma Database
# -----------------------------

client = chromadb.Client()

collection = client.get_or_create_collection("rag_pdf")

# Avoid duplicate IDs if rerun
try:
    collection.delete(ids=[str(i) for i in range(len(chunks))])
except:
    pass

collection.add(
    documents=chunks,
    embeddings=embeddings,
    ids=[str(i) for i in range(len(chunks))]
)

print("Vector Database Ready")

# -----------------------------
# Question Loop
# -----------------------------

while True:

    question = input("\nQuestion : ")

    if question.lower() == "exit":
        break

    query_embedding = embedder.encode(question).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3
    )

    context = "\n".join(results["documents"][0])

    prompt = f"""
Answer the question ONLY using the context below.

Context:

{context}

Question:
{question}
"""

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\nAnswer:\n")

    print(response["message"]["content"])