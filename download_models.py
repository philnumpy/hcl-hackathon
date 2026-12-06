"""Download every local model once and time it on this laptop.

    python download_models.py

Reads DEVICE, EMBED_MODEL and RERANK_MODEL from .env. Run it again if a download fails: it resumes.
Ends with "All models cached." when everything worked.
"""
import os
import sys
import time
import warnings
from contextlib import contextmanager

from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore", message=".*symlink.*")  # harmless on Windows: the cache just uses more disk

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_SLOW_S = 1.5  # above this, rerank only the top 10 on this laptop

PASSAGES = [f"Order {1000 + i} was delayed because the courier missed the pickup window on day {i % 7 + 1}."
            for i in range(100)]
QUERY = "Why was my order delayed?"
failures: list[str] = []


@contextmanager
def step(name: str):
    t0 = time.perf_counter()
    try:
        yield
        print(f"  ok    {name:<38} {time.perf_counter() - t0:6.2f} s")
    except Exception as e:  # keep going so one failure doesn't hide the others
        failures.append(name)
        print(f"  FAIL  {name:<38} {type(e).__name__}: {e}")


def pick_device() -> str:
    import torch
    want = os.getenv("DEVICE", "cpu").lower()
    if want == "cuda":
        if torch.cuda.is_available():
            print(f"device: cuda ({torch.cuda.get_device_name(0)})")
            return "cuda"
        print("device: cpu  (DEVICE=cuda in .env, but torch cannot see a GPU: see SETUP_STEPS.md, part B)")
        return "cpu"
    print(f"device: cpu  (torch {torch.__version__}, {os.cpu_count()} CPU threads)")
    return "cpu"


def main():
    print(f"python {sys.version.split()[0]}")
    device = pick_device()
    print(f"embedding model: {EMBED_MODEL}\nreranker model:  {RERANK_MODEL}\n")

    # 1. Embeddings with sentence-transformers (CPU or GPU)
    from sentence_transformers import CrossEncoder, SentenceTransformer
    with step("download/load embedder"):
        embedder = SentenceTransformer(EMBED_MODEL, device=device)
    if "embedder" in locals():
        with step("embed 100 passages"):
            vecs = embedder.encode(PASSAGES, batch_size=32, normalize_embeddings=True)
            assert len(vecs) == 100

    # 2. The same embedder through fastembed (ONNX, fast on CPU laptops)
    with step("download/load fastembed embedder"):
        from fastembed import TextEmbedding
        fe = TextEmbedding(EMBED_MODEL)
    if "fe" in locals():
        with step("fastembed 100 passages"):
            assert len(list(fe.embed(PASSAGES))) == 100

    # 3. Cross-encoder reranker
    with step("download/load reranker"):
        reranker = CrossEncoder(RERANK_MODEL, device=device)
    if "reranker" in locals():
        reranker.predict([(QUERY, PASSAGES[0])])  # warm-up, not timed
        t0 = time.perf_counter()
        with step("rerank 20 candidates"):
            reranker.predict([(QUERY, p) for p in PASSAGES[:20]])
        if time.perf_counter() - t0 > RERANK_SLOW_S:
            print(f"        -> over {RERANK_SLOW_S} s: on this laptop rerank only the top 10 candidates")

    # 4. OCR models (RapidOCR downloads them on first use)
    with step("download/load OCR + read one image"):
        import numpy as np
        from PIL import Image, ImageDraw
        from rapidocr import RapidOCR
        img = Image.new("RGB", (480, 80), "white")
        ImageDraw.Draw(img).text((10, 25), "Invoice 4821 total 1500", fill="black")
        RapidOCR()(np.array(img))

    print()
    if failures:
        print(f"{len(failures)} step(s) failed: {', '.join(failures)}. Fix the error above and run this again.")
        sys.exit(1)
    print("All models cached.")


if __name__ == "__main__":
    main()
