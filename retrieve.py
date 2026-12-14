import chromadb
from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to the existing vector database
client = chromadb.PersistentClient(path="./vectorstore")

# Access the stored documents
collection = client.get_collection(name="company_documents")

# User question
query = "What is the company's remote work policy?"

# Convert question into an embedding
query_embedding = model.encode(query)

# Search for the 3 most relevant chunks
results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
)

# Display retrieved chunks
for i, document in enumerate(results["documents"][0]):
    print(f"\nResult {i+1}:")
    print(document)