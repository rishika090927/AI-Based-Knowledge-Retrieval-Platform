
from collections import defaultdict, Counter
import hashlib

from retrieval_engine import (
    get_chroma_collection,
    generate_query_embedding
)


def diagnose():

    collection = get_chroma_collection()

    print("\n========== CHROMADB DIAGNOSTIC ==========")

    # ------------------------------------------
    # 1. READ ALL STORED RECORDS
    # ------------------------------------------

    print("\nTotal indexed records:", collection.count())

    data = collection.get(
        include=["metadatas", "documents"]
    )

    ids = data.get("ids", [])
    metadatas = data.get("metadatas") or []
    documents = data.get("documents") or []

    grouped = defaultdict(list)
    chroma_id_counts = Counter()

    for index, chroma_id in enumerate(ids):

        metadata = (
            metadatas[index]
            if index < len(metadatas)
            else None
        )

        text = (
            documents[index]
            if index < len(documents)
            else ""
        )

        chroma_id_counts[chroma_id] += 1

        if not metadata:
            print("\nWARNING: Missing metadata for:", chroma_id)
            continue

        document_id = metadata.get("document_id")
        document_name = metadata.get(
            "document_name", "Unknown"
        )

        chunk_id = metadata.get("chunk_id")

        grouped[document_id].append({
            "chroma_id": chroma_id,
            "document_name": document_name,
            "chunk_id": chunk_id,
            "text": text or ""
        })

    # ------------------------------------------
    # 2. CHECK DUPLICATE CHROMADB IDS
    # ------------------------------------------

    print("\n========== CHROMADB ID CHECK ==========")

    duplicate_chroma_ids = [
        key for key, count in chroma_id_counts.items()
        if count > 1
    ]

    if duplicate_chroma_ids:
        print("Duplicate ChromaDB IDs:", duplicate_chroma_ids)
    else:
        print("No duplicate ChromaDB IDs found.")

    # ------------------------------------------
    # 3. CHECK EACH DOCUMENT
    # ------------------------------------------

    print("\n========== DOCUMENT-WISE ANALYSIS ==========")

    for document_id, records in grouped.items():

        document_name = records[0]["document_name"]

        chunk_ids = [
            record["chunk_id"]
            for record in records
            if record["chunk_id"] is not None
        ]

        unique_chunk_ids = set(chunk_ids)

        duplicate_chunk_ids = [
            chunk_id
            for chunk_id, count in Counter(chunk_ids).items()
            if count > 1
        ]

        text_hashes = [
            hashlib.sha256(
                record["text"].encode("utf-8")
            ).hexdigest()
            for record in records
            if record["text"]
        ]

        duplicate_texts = [
            digest
            for digest, count in Counter(text_hashes).items()
            if count > 1
        ]

        print("\n------------------------------------------")
        print("Document:", document_name)
        print("Document ID:", document_id)

        print("Total records:", len(records))
        print("Total chunk IDs:", len(chunk_ids))
        print("Unique chunk IDs:", len(unique_chunk_ids))

        print("Duplicate chunk IDs:", duplicate_chunk_ids)
        print("Duplicate text groups:", len(duplicate_texts))

        # Check sequential chunk IDs.
        try:
            numeric_ids = sorted(int(value) for value in chunk_ids)

            if numeric_ids:
                expected_ids = list(
                    range(1, max(numeric_ids) + 1)
                )

                missing_ids = sorted(
                    set(expected_ids) - set(numeric_ids)
                )

                print("Missing chunk IDs:", missing_ids)

        except (ValueError, TypeError):
            print("Chunk IDs are not all numeric.")

        # Display first 20 records.
        print("\nStored chunk records:")

        for record in records[:20]:

            print(
                "Chroma ID:", record["chroma_id"],
                "| Chunk ID:", record["chunk_id"],
                "| Text length:", len(record["text"])
            )

        if len(records) > 20:
            print("Additional records omitted.")

    # ------------------------------------------
    # 4. CHECK RETRIEVAL RESULTS
    # ------------------------------------------

    print("\n========== RETRIEVAL DUPLICATE TEST ==========")

    question = input(
        "\nEnter a test question (or press Enter to skip): "
    ).strip()

    if question:

        try:

            query_embedding = generate_query_embedding(question)

            result_count = min(10, collection.count())

            if result_count == 0:
                print("No records available for retrieval.")

            else:

                results = collection.query(
                    query_embeddings=[
                        query_embedding.tolist()
                    ],
                    n_results=result_count,
                    include=[
                        "documents",
                        "metadatas",
                        "distances"
                    ]
                )

                retrieved_documents = results["documents"][0]
                retrieved_metadatas = results["metadatas"][0]
                distances = results["distances"][0]

                seen_chunks = set()
                seen_texts = set()

                for rank, (text, metadata, distance) in enumerate(
                    zip(
                        retrieved_documents,
                        retrieved_metadatas,
                        distances
                    ),
                    start=1
                ):

                    metadata = metadata or {}

                    document_id = metadata.get("document_id")
                    chunk_id = metadata.get("chunk_id")

                    chunk_key = (document_id, str(chunk_id))

                    text_hash = hashlib.sha256(
                        (text or "").encode("utf-8")
                    ).hexdigest()

                    print("\nResult:", rank)
                    print("Document:", metadata.get("document_name"))
                    print("Document ID:", document_id)
                    print("Chunk ID:", chunk_id)
                    print("Similarity:", round(1 - distance, 4))
                    print("Text:", (text or "")[:200])

                    if chunk_key in seen_chunks:
                        print("WARNING: Duplicate document/chunk ID!")

                    if text_hash in seen_texts:
                        print("WARNING: Duplicate retrieved text!")

                    seen_chunks.add(chunk_key)
                    seen_texts.add(text_hash)

        except Exception as error:
            print("\nRetrieval diagnostic error:", str(error))

    else:
        print("Retrieval test skipped.")

    print("\n========== DIAGNOSTIC COMPLETE ==========")


if __name__ == "__main__":
    diagnose()
