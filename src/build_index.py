"""Build the ChromaDB verse index on this computer (notebook 05, Tasks 6-9, as a command).

Usage (from the project folder):
    python -m src.build_index              # build, or finish an interrupted build
    python -m src.build_index --rebuild    # delete the collection and build it again

It embeds the 6,236 normalised verses with BAAI/bge-m3 and stores them, with their
references and original text, in ./chroma_db.  Takes about 3 minutes on a GPU and
10-30 minutes on a CPU.  Safe to run again: existing records are updated, never duplicated.
"""
import argparse
import sys
import time

import numpy as np

from .quran_qa_engine import (SetupError, _pick_device, ensure_utf8_console, load_config, load_verses)
from .quran_safeguards import compute_dataset_fingerprint


def main(argv=None):
    ensure_utf8_console()
    parser = argparse.ArgumentParser(description="Build the Quran verse index (BGE-M3 + ChromaDB).")
    parser.add_argument("--rebuild", action="store_true", help="delete the existing collection first")
    parser.add_argument("--batch-size", type=int, default=32, help="embedding batch size (lower it if memory runs out)")
    args = parser.parse_args(argv)
    cfg = load_config()

    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        print(f"Missing package: {error.name}. Run: pip install -r requirements.txt")
        return 1

    try:
        df, _ = load_verses(cfg)
    except SetupError as error:
        print("Problem:", error.message)
        for step in error.fix:
            print("  -", step.replace("`", ""))
        return 1

    chunks = [{
        "chunk_id": row.verse_id, "text": row.ar_normalized, "original_text": row.ar_uthmani,
        "surah": int(row.surah), "ayah": int(row.ayah), "verse_id": row.verse_id,
    } for row in df.itertuples()]
    fingerprint = compute_dataset_fingerprint([c["chunk_id"] for c in chunks], [c["text"] for c in chunks])

    device = _pick_device(cfg.device)
    print(f"Loading {cfg.embedding_model} on {device} (the first run downloads about 2.3 GB) ...")
    model = SentenceTransformer(cfg.embedding_model, device=device)
    model.max_seq_length = 512

    print(f"Embedding {len(chunks):,} verses ...")
    started = time.perf_counter()
    embeddings = model.encode([c["text"] for c in chunks], batch_size=args.batch_size, show_progress_bar=True,
                              convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    assert embeddings.shape == (len(chunks), 1024) and np.isfinite(embeddings).all(), "unexpected embeddings"
    print(f"Embedded in {time.perf_counter() - started:.0f} s")

    expected_metadata = {"hnsw:space": "cosine", "embedding_model": cfg.embedding_model,
                         "embedding_dimension": int(embeddings.shape[1]), "dataset_sha256": fingerprint}
    cfg.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
    names = {item if isinstance(item, str) else item.name for item in client.list_collections()}
    if args.rebuild and cfg.collection_name in names:
        client.delete_collection(cfg.collection_name)
        names.discard(cfg.collection_name)
        print("Deleted the old collection.")
    if cfg.collection_name in names:
        collection = client.get_collection(cfg.collection_name)
        existing = collection.metadata or {}
        mismatches = {k: (existing.get(k), v) for k, v in expected_metadata.items() if existing.get(k) != v}
        if mismatches:
            print("The existing collection was built with different settings:", mismatches)
            print("Run again with --rebuild.")
            return 1
    else:
        collection = client.create_collection(name=cfg.collection_name, metadata=expected_metadata)

    for start in range(0, len(chunks), 500):
        batch = chunks[start:start + 500]
        collection.upsert(
            ids=[c["chunk_id"] for c in batch], documents=[c["text"] for c in batch],
            embeddings=embeddings[start:start + 500].tolist(),
            metadatas=[{"surah": c["surah"], "ayah": c["ayah"], "verse_id": c["verse_id"],
                        "language": "Arabic", "original_text": c["original_text"]} for c in batch])

    if collection.count() != len(chunks) or set(collection.get()["ids"]) != {c["chunk_id"] for c in chunks}:
        print("Verification failed: the stored records do not match the dataset. Run again with --rebuild.")
        return 1
    print(f"Done: {collection.count():,} verses stored in {cfg.chroma_dir} (collection '{cfg.collection_name}').")
    print("Next: python -m src.check_setup")
    return 0


if __name__ == "__main__":
    sys.exit(main())
