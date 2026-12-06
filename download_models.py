"""Run once tonight on every laptop that will run the app, with internet,
after installing requirements.txt:

    python download_models.py

It downloads every model into a permanent local cache (about 1.2 GB in total),
so tomorrow works offline, and it times each step on this laptop.
"""
import os
import time
from pathlib import Path

# FastEmbed would otherwise cache in the Windows temp folder, which Windows can clean up.
FASTEMBED_CACHE = str(Path.home() / ".cache" / "fastembed")
os.environ.setdefault("FASTEMBED_CACHE_PATH", FASTEMBED_CACHE)

import torch  # noqa: E402
from fastembed import TextEmbedding  # noqa: E402
from rapidocr import RapidOCR  # noqa: E402
from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402

EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"             # team-wide embedding model
RERANK_MODEL = "Alibaba-NLP/gte-reranker-modernbert-base"  # cross-encoder reranker
FAST_CPU_MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"        # quantized Nomic for slow CPUs

# Nomic REQUIRES these prefixes. Without them, retrieval quality quietly drops.
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def timed(label, fn):
    start = time.perf_counter()
    result = fn()
    print(f"{label:<36} {time.perf_counter() - start:6.2f} s")
    return result


def load_embedder(device):
    try:
        return SentenceTransformer(EMBED_MODEL, device=device)
    except Exception:
        # Older library versions need Nomic's own model code.
        return SentenceTransformer(EMBED_MODEL, device=device, trust_remote_code=True)


device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} | device: {device}"
      + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

chunks = ["Employees may carry forward up to 10 days of unused annual leave."] * 200
query = "How many leave days can I carry over?"
docs = [DOC_PREFIX + c for c in chunks]

embedder = timed("load Nomic embed v1.5", lambda: load_embedder(device))
timed("embed 200 chunks", lambda: embedder.encode(docs, batch_size=32, normalize_embeddings=True))
timed("embed 1 query", lambda: embedder.encode([QUERY_PREFIX + query], normalize_embeddings=True))

reranker = timed("load reranker", lambda: CrossEncoder(RERANK_MODEL, device=device))
# The reranker takes plain text: no Nomic prefixes here.
timed("rerank 20 candidates", lambda: reranker.predict([(query, c) for c in chunks[:20]]))

fast = timed("load quantized Nomic (FastEmbed)", lambda: TextEmbedding(FAST_CPU_MODEL, cache_dir=FASTEMBED_CACHE))
timed("embed 200 chunks (quantized)", lambda: list(fast.embed(docs)))

timed("load RapidOCR", RapidOCR)

print("\nAll models cached. Tomorrow, set HF_HUB_OFFLINE=1 so nothing waits on venue Wi-Fi.")
print("If 'rerank 20 candidates' is over ~1.5 s here, rerank only the top 10 on this laptop.")
print("If 'embed 200 chunks' is much slower than the quantized line, use the quantized model on this laptop.")
