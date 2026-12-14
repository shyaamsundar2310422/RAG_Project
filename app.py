import ollama
import chromadb
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
client = chromadb.PersistentClient(path="./vectorstore")
collection = client.get_collection(name="company_documents")


# STEP 1: Retrieve relevant documents
def retrieve_documents(question):

    query_embedding = model.encode(question)

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=3
    )

    documents = results["documents"][0]

    context = "\n\n".join(documents)

    return context


# STEP 2: Generate answer using Gemma 3
def generate_answer(context, question):

    prompt = f"""
    You are a helpful company policy assistant.

    Answer using ONLY the provided context.
    If the answer is unavailable, say you don't have
    enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = ollama.chat(
        model="gemma3:4b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


# STEP 3: Run the complete RAG pipeline
question = input("Ask a question about company policy: ")

context = retrieve_documents(question)

answer = generate_answer(context, question)

print("\nGenerated Answer:")
print(answer)