from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from transformers import pipeline

# Load embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

# ✅ CORRECT path (matches your folder)
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# Load LLM (simple & offline)
qa_pipeline = pipeline(
    "text-generation",
    model="google/flan-t5-small",
    max_new_tokens=256
)

def ask(question: str):
    # Retrieve relevant docs
    docs = vectorstore.similarity_search(question, k=3)

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful assistant that answers questions about Indian government schemes.

Context:
{context}

Question:
{question}

Answer clearly:
"""

    response = qa_pipeline(prompt)
    return response[0]["generated_text"]
