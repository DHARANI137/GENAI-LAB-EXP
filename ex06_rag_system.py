"""
Ex. No: 6
RETRIEVAL-AUGMENTED GENERATION (RAG) SYSTEM USING VECTOR DATABASES

Aim:
To build a Retrieval-Augmented Generation (RAG) system that retrieves relevant document
chunks from a vector database and uses an LLM to generate grounded answers.
"""

from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import pipeline

# 1. Knowledge base
documents = [
    "The Eiffel Tower is located in Paris, France and was completed in 1889.",
    "Retrieval-Augmented Generation combines document retrieval with text generation.",
    "Python is a popular high-level programming language used in AI development.",
    "Vector databases store embeddings and support fast similarity search."
]

# 2. Embed documents
print("Loading sentence embedding model (all-MiniLM-L6-v2)...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = embed_model.encode(documents)

# 3. Build FAISS index
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings).astype("float32"))

# 4. Query and retrieve top-2 relevant chunks
query = "What is RAG in AI?"
query_embedding = embed_model.encode([query])
D, I = index.search(np.array(query_embedding).astype("float32"), k=2)
retrieved_chunks = [documents[i] for i in I[0]]

# 5. Build augmented prompt and generate answer
context = " ".join(retrieved_chunks)
prompt = f"Context: {context}\nQuestion: {query}\nAnswer:"

print("Loading LLM (google/flan-t5-base)...")
generator = pipeline("text2text-generation", model="google/flan-t5-base")
answer = generator(prompt, max_length=60)

print("\n--- Output ---")
print("Retrieved Context:", retrieved_chunks)
print("Answer:", answer[0]["generated_text"])
