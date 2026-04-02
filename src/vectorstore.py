import json
import logging
import os
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from langchain_core.documents import Document as LCDocument
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    EMBED_BATCH_SIZE,
    EMBED_CPU_THREADS,
    EMBED_MAX_SEQ_LENGTH,
    EMBED_MODEL_ID,
    DB_PATH,
)

log = logging.getLogger(__name__)

if EMBED_CPU_THREADS > 0:
    os.environ["OMP_NUM_THREADS"] = str(EMBED_CPU_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(EMBED_CPU_THREADS)
    torch.set_num_threads(EMBED_CPU_THREADS)
    torch.set_num_interop_threads(max(1, EMBED_CPU_THREADS // 2))

encoder = SentenceTransformer(EMBED_MODEL_ID, trust_remote_code=True, device="cpu")
if EMBED_MAX_SEQ_LENGTH > 0:
    encoder.max_seq_length = EMBED_MAX_SEQ_LENGTH

VECTORS_PATH = Path(f"{DB_PATH}.vectors.npy")
METADATA_PATH = Path(f"{DB_PATH}.metadata.jsonl")
MARKER_PATH = Path(DB_PATH)


@dataclass
class LocalVectorStore:
    embeddings: np.ndarray
    docs: list[LCDocument]

    def __post_init__(self):
        self.embeddings = np.asarray(self.embeddings, dtype=np.float32)
        self._norms = np.linalg.norm(self.embeddings, axis=1)
        self._norms[self._norms == 0.0] = 1e-12

    def similarity_search_with_score(self, query: str, k: int = 3):
        if not self.docs:
            return []

        query_embedding = np.asarray(
            encoder.encode([query], batch_size=1, normalize_embeddings=False, show_progress_bar=False)[0],
            dtype=np.float32,
        )
        query_norm = float(np.linalg.norm(query_embedding))
        if query_norm == 0.0:
            return []

        similarities = (self.embeddings @ query_embedding) / (self._norms * query_norm)
        k = max(1, min(k, len(similarities)))
        top_indices = np.argpartition(-similarities, kth=k - 1)[:k]
        top_indices = top_indices[np.argsort(-similarities[top_indices])]
        return [(self.docs[i], float(similarities[i])) for i in top_indices]


def _save_store(store: LocalVectorStore):
    np.save(VECTORS_PATH, store.embeddings)
    with METADATA_PATH.open("w", encoding="utf-8") as f:
        for doc in store.docs:
            row = {"page_content": doc.page_content, "metadata": doc.metadata}
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
    MARKER_PATH.write_text("local-numpy-vectorstore-v1\n", encoding="utf-8")


def _load_store():
    if not VECTORS_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Vector index files are missing. Run 'reindex_docs' first.")

    embeddings = np.load(VECTORS_PATH)
    docs: list[LCDocument] = []
    with METADATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(LCDocument(page_content=row["page_content"], metadata=row["metadata"]))

    if len(docs) != len(embeddings):
        raise ValueError("Vector index metadata and embeddings length mismatch.")
    return LocalVectorStore(embeddings=embeddings, docs=docs)


def get_existing_vectorstore():
    return _load_store()


def chunk_hash(content: str) -> str:
    return hashlib.sha1(content.encode("utf-8", errors="ignore")).hexdigest()


def embed_documents(docs, batch_size=EMBED_BATCH_SIZE):
    if not docs:
        return np.zeros((0, 0), dtype=np.float32)

    effective_bs = max(16, min(batch_size, len(docs)))
    chunks: list[np.ndarray] = []
    for i in tqdm(range(0, len(docs), effective_bs), desc="Embedding and indexing"):
        batch = docs[i : i + effective_bs]
        texts = [doc.page_content for doc in batch]
        batch_embeddings = np.asarray(
            encoder.encode(
                texts,
                batch_size=min(effective_bs, len(texts)),
                normalize_embeddings=False,
                show_progress_bar=False,
                convert_to_numpy=True,
            ),
            dtype=np.float32,
        )
        chunks.append(batch_embeddings)
    return np.vstack(chunks)


def save_vectorstore(docs, embeddings):
    store = LocalVectorStore(embeddings=np.asarray(embeddings, dtype=np.float32), docs=docs)
    _save_store(store)
    return store


def create_vectorstore(docs, batch_size=EMBED_BATCH_SIZE):
    if not docs:
        raise ValueError("Cannot create vectorstore with zero documents.")

    log.info(f"Embedding and indexing {len(docs)} chunks...")
    all_embeddings = embed_documents(docs, batch_size=batch_size)
    return save_vectorstore(docs, all_embeddings)
