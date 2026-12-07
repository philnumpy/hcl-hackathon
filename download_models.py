"""Cache and smoke-test the two local models used by the assistant."""

import argparse
import os

import numpy as np
from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder, SentenceTransformer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only the local Hugging Face cache.")
    args = parser.parse_args()
    load_dotenv()

    device = os.getenv("DEVICE", "cpu")
    embed_id = os.getenv("EMBEDDING_MODEL", "nomic-ai/nomic-embed-text-v1.5")
    rerank_id = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    model_files = ["*.json", "*.txt", "model.safetensors"]
    embed_path = snapshot_download(embed_id, allow_patterns=model_files, local_files_only=args.offline, token=False)
    rerank_path = snapshot_download(rerank_id, allow_patterns=model_files, local_files_only=args.offline, token=False)

    embedder = SentenceTransformer(embed_path, device=device, local_files_only=True)
    vectors = embedder.encode(
        ["search_document: Acts and regulations", "search_query: What is legislation?"],
        normalize_embeddings=True,
    )
    if vectors.shape != (2, 768) or not np.isfinite(vectors).all():
        raise RuntimeError(f"Unexpected Nomic embedding output with shape {vectors.shape}")

    reranker = CrossEncoder(rerank_path, device=device, local_files_only=True)
    scores = reranker.predict(
        [
            ("What is legislation?", "Legislation consists of laws."),
            ("What is legislation?", "The sky often looks blue."),
        ]
    )
    if not np.isfinite(scores).all() or scores[0] <= scores[1]:
        raise RuntimeError("MiniLM ranked the smoke-test passages incorrectly")

    print(f"Verified {embed_id} and {rerank_id} on {device}.")


if __name__ == "__main__":
    main()
