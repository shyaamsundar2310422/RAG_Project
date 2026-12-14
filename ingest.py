from pypdf import PdfReader


# STEP 1: Load PDF
def load_pdf(file_path):

    reader = PdfReader(file_path)

    text = ""

    for page in reader.pages:
        extracted = page.extract_text()

        if extracted:
            text += extracted + "\n"

    return text


# STEP 2: Split text into chunks
def chunk_text(text, chunk_size=500, overlap=50):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end]

        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# STEP 3: Execute pipeline
document = load_pdf("data/company_policy.pdf")

chunks = chunk_text(document)

print("Total chunks:", len(chunks))

for i, chunk in enumerate(chunks[:3]):
    print(f"\nChunk {i+1}:")
    print(chunk)

# STEP 4: Generate embeddings

from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(chunks)

print("\nEmbedding generation completed!")

print("Embedding shape:", embeddings.shape)

print("First embedding:")
print(embeddings[0])

# STEP 5: Store embeddings in ChromaDB

import chromadb

# Create persistent database
client = chromadb.PersistentClient(
    path="./vectorstore"
)

# Create collection
collection = client.get_or_create_collection(
    name="company_documents"
)

# Store chunks and embeddings
collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings.tolist()
)

print("\nDocuments stored successfully!")

print("Total documents:",
      collection.count())