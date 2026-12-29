
from retrieval_engine import get_chroma_collection

collection = get_chroma_collection()

print("Total chunks in ChromaDB:", collection.count())

data = collection.get(
    include=["metadatas"]
)

seen = set()
duplicates = []

for metadata in data["metadatas"]:
    key = (
        metadata.get("document_id"),
        metadata.get("chunk_id")
    )

    if key in seen:
        duplicates.append(key)
    else:
        seen.add(key)

print("Unique document/chunk combinations:", len(seen))
print("Duplicate combinations:", duplicates)
