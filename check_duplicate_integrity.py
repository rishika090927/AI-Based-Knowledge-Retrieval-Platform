
from pathlib import Path
import json
import numpy as np

from retrieval_engine import get_chroma_collection

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
CHUNKS_DIR = BASE_DIR / "processed_chunks"

DUPLICATE_GROUPS = {
    "solar_system_test_data.pdf": [
        "df6de1db1e7f4d7baa3de09ed865eb18",
        "1e88dd3bb75f4d1aaba0663a73177a2c",
        "38260aa3a8e34ab781d108c4abeab80b",
        "3bf375bb8227496fabb4ed01160cacb6",
        "70b91ef5c6df4b46a2a53ea47358fb65",
        "74a982b966b746a2bc10dc7ffbb0f5b7",
        "81f17dd8966d456ea753104ba187d64b",
        "8ef4680e33fd4aef95d62b85240943f4",
        "8f0a211d09a24cddb53b9210ad496ac2",
        "a0ca749a597a479c84b91fa78bcae230",
        "b51b147684bc4711955afb26ef7008c0",
        "ba31ac5e7e0f4b548df3ae1bfead98f3",
        "c249744e53be4430a1545b91d38ae12d",
        "d7488a62ac544ba8b607d7fb9343c9cb",
        "d78499611b0f4bb9b59447e1b8609935",
        "f19fe800d36844f3a75ef9de9c557bca",
        "fb46a9785824470fb0a796bbba5a0930",
        "a7180f121f4c41eea0200818fcea9682",
        "967f529db7044a94ba9359208e5da293",
        "42d81cc8497848d78b82f619e312e787",
        "24ee2cc35171469fb72bf7dd59faf59d",
        "d31d19a269104deca4f81f098bc4b77c",
        "7050a00a89c3471c8c9c8f0fa2b88618",
        "d192e9926f48465c9f754bb5bd47bfe4",
    ],
    "Solar_System_Overview.pdf": [
        "09dd6e3aa94749e9ae75c7b394a48484",
        "0ec1cbd0660646df9c43d86e86764867",
        "3a52c5abf34c42eaa1498e6d76fd8396",
        "3cf0022416e840c182ebec851cb7bf8c",
        "54610898ffe04378b45cbdc88540dfe6",
        "9e94a0221f35421bb24577cb8d15f852",
        "c27a71d4a9194c0cb6b855ac40a951ae",
        "d53d3e69c43942dfa074fcd8c5d3a2db",
    ],
    "Simple_Guide_to_Brewing_Tea.pdf": [
        "16d5f21e74ca4fe8ab73044890960f32",
        "179f390f87fc4ecbaa70b87c50165155",
        "1a6bae86202c48689ed8e3e57bf00bf7",
        "1da4ce7a6b954c339d1a67b8be9306b0",
        "41748c2fea0e483985d40181e9350b9c",
        "479c932ec1894879a07d41dfb60246d9",
        "6d5dc226e1c94e0c92e88b767eb401f1",
        "6fa15619ef384802936c461a9b8da682",
        "90264ea1aad64ba88153b21e663f6c57",
        "d6d48be407cf41fba23f691feb267abf",
        "5ee3c97a33f64e6bae1632252312e864",
    ],
    "Intro_to_Machine_Learning.pdf": [
        "218da09efd984a58bd5a2c2835e2e305",
        "6c2c1105e33b4bf3b14f6218790f951a",
        "9eb969147ca440bf90e63bc0a325a727",
    ],
    "Rishika_Bhattacharjee_Resume (9).pdf": [
        "4031ff78d4bc4e9dab56c2020aafd85a",
        "7648d3dae561428fb22b40ce3ab0ab53",
        "94f015866d6d41a8a0354386728b7032",
    ],
    "photosynthesis.docx": [
        "d61eee84af894384a40529e9517616db",
        "0d1de8f1c22f4eeea0a8cafc2ba4c521",
    ],
}

def matching_files(folder, document_id, suffix=None):
    if not folder.exists():
        return []
    results = [
        path for path in folder.rglob("*")
        if path.is_file()
        and document_id in path.name
        and (suffix is None or path.suffix.lower() == suffix)
    ]
    return results

def inspect_json(path):
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            chunks = data.get("chunks")
            if isinstance(chunks, list):
                return len(chunks), "chunks list found"

            return None, f"JSON keys: {list(data.keys())}"

        if isinstance(data, list):
            return len(data), "JSON contains a list"

        return None, "Unrecognized JSON structure"

    except Exception as error:
        return None, f"JSON read error: {error}"

def inspect_npz(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            return {
                name: data[name].shape
                for name in data.files
            }
    except Exception as error:
        return f"NPZ read error: {error}"

print("\n========== DUPLICATE INTEGRITY CHECK ==========")

collection = get_chroma_collection()
all_records = collection.get(include=["metadatas"])

metadata_by_id = {}

for record_id, metadata in zip(
    all_records["ids"], all_records["metadatas"]
):
    if metadata:
        document_id = metadata.get("document_id")
        if document_id:
            metadata_by_id.setdefault(document_id, []).append(
                (record_id, metadata)
            )

total_checked = 0

for filename, document_ids in DUPLICATE_GROUPS.items():
    print(f"\n\nDOCUMENT: {filename}")
    print("-" * 65)

    for document_id in document_ids:
        total_checked += 1

        records = metadata_by_id.get(document_id, [])
        chroma_count = len(records)

        uploads = matching_files(UPLOAD_DIR, document_id)
        json_files = matching_files(CHUNKS_DIR, document_id, ".json")
        npz_files = matching_files(CHUNKS_DIR, document_id, ".npz")

        print(f"\nDocument ID: {document_id}")
        print(f"ChromaDB records: {chroma_count}")

        print("Original upload:",
              "FOUND" if uploads else "MISSING")
        print("Processed JSON:",
              "FOUND" if json_files else "MISSING")
        print("Embedding NPZ:",
              "FOUND" if npz_files else "MISSING")

        for path in uploads:
            print("  Upload file:", path.relative_to(BASE_DIR))

        json_chunk_count = None
        for path in json_files:
            count, note = inspect_json(path)
            print("  JSON file:", path.relative_to(BASE_DIR))
            print("  JSON chunk count:", count)
            print("  JSON details:", note)
            if count is not None:
                json_chunk_count = count

        for path in npz_files:
            print("  NPZ file:", path.relative_to(BASE_DIR))
            print("  NPZ arrays:", inspect_npz(path))

        if json_chunk_count is not None:
            print(
                "Chunk count comparison:",
                "MATCH" if json_chunk_count == chroma_count
                else "MISMATCH"
            )

        if not records:
            print("WARNING: No ChromaDB records found for this ID.")

print("\n========== CHECK COMPLETE ==========")
print("Document IDs checked:", total_checked)
print("This script did not modify or delete any data.")
