import logging
from pathlib import Path
import numpy as np
from config import DB_PATH
from document import Document
from file_utils import get_file_paths, needs_rebuild
from document_loader import load_and_chunk_docs
from vectorstore import get_existing_vectorstore, embed_documents, save_vectorstore, chunk_hash
from index_manifest import load_manifest, save_manifest, file_signature, file_id

log = logging.getLogger(__name__)

_vectorstore = None


def get_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore

    if Path(DB_PATH).exists():
        log.info("Loading existing database...")
        try:
            _vectorstore = get_existing_vectorstore()
        except Exception as e:
            log.warning(f"Existing index could not be loaded, reindex required: {e}")
            _vectorstore = None
    else:
        log.warning("No database exists. Please run 'reindex_docs' first.")
        _vectorstore = None

    return _vectorstore


def reindex_docs():
    file_paths = get_file_paths()
    if not file_paths:
        return "No supported documents found in 'store/' directory."
    return _reindex_file_paths(file_paths)


def _reindex_file_paths(file_paths):
    global _vectorstore
    log.info(f"Starting reindex of {len(file_paths)} documents...")
    try:
        previous = None
        try:
            previous = get_existing_vectorstore()
        except Exception:
            previous = None

        manifest = load_manifest()
        current_paths = set(file_paths)
        manifest_files = manifest.get("files", {})

        changed_paths = []
        unchanged_paths = set()
        for path in file_paths:
            sig = file_signature(path)
            prev = manifest_files.get(path)
            if not prev or prev.get("size") != sig["size"] or prev.get("mtime_ns") != sig["mtime_ns"]:
                changed_paths.append(path)
            else:
                unchanged_paths.add(path)

        deleted_paths = set(manifest_files.keys()) - current_paths
        if previous is None:
            changed_paths = list(file_paths)
            unchanged_paths = set()
            deleted_paths = set()

        if not changed_paths and not deleted_paths and previous is not None:
            _vectorstore = previous
            return "Index is already up to date. No files required reindexing."

        kept_docs = []
        kept_embeddings = []
        reusable_by_source_hash = {}
        if previous is not None:
            for i, doc in enumerate(previous.docs):
                source = str(doc.metadata.get("source") or "")
                h = chunk_hash(doc.page_content)
                reusable_by_source_hash.setdefault(source, {})[h] = (doc, previous.embeddings[i])
                if source in unchanged_paths:
                    kept_docs.append(doc)
                    kept_embeddings.append(previous.embeddings[i])

        changed_docs = load_and_chunk_docs(changed_paths) if changed_paths else []
        reused_changed_docs = []
        reused_changed_embeddings = []
        docs_to_embed = []

        for doc in changed_docs:
            source = str(doc.metadata.get("source") or "")
            h = chunk_hash(doc.page_content)
            reusable = reusable_by_source_hash.get(source, {}).get(h)
            if reusable is not None:
                reused_doc, reused_embedding = reusable
                reused_changed_docs.append(doc)
                reused_changed_embeddings.append(reused_embedding)
            else:
                docs_to_embed.append(doc)

        embedded_new = (
            embed_documents(docs_to_embed)
            if docs_to_embed
            else np.zeros((0, previous.embeddings.shape[1] if previous is not None else 0), dtype=np.float32)
        )

        final_docs = kept_docs + reused_changed_docs + docs_to_embed
        if kept_embeddings or reused_changed_embeddings:
            reused_arr = np.asarray(reused_changed_embeddings, dtype=np.float32) if reused_changed_embeddings else None
            kept_arr = np.asarray(kept_embeddings, dtype=np.float32)
            parts = [arr for arr in [kept_arr, reused_arr, embedded_new] if arr is not None and arr.size > 0]
            final_embeddings = np.vstack(parts) if len(parts) > 1 else parts[0]
        else:
            final_embeddings = embedded_new

        if not final_docs:
            raise ValueError("Reindex produced zero chunks; refusing to save empty index.")

        _vectorstore = save_vectorstore(final_docs, final_embeddings)

        new_manifest = {"version": 1, "files": {}, "chunks": {}}
        for path in file_paths:
            sig = file_signature(path)
            new_manifest["files"][path] = {
                "size": sig["size"],
                "mtime_ns": sig["mtime_ns"],
                "file_id": file_id(path),
            }

        for idx, doc in enumerate(final_docs):
            source = str(doc.metadata.get("source") or "")
            if not source:
                continue
            fid = new_manifest["files"].get(source, {}).get("file_id")
            if fid is None:
                continue
            ch = chunk_hash(doc.page_content)
            cid = f"{fid}:{idx}:{ch}"
            new_manifest["chunks"][cid] = {"file_id": fid, "hash": ch}

        save_manifest(new_manifest)
        return (
            f"Incremental reindex complete. changed={len(changed_paths)}, "
            f"deleted={len(deleted_paths)}, reused_chunks={len(kept_docs)}, "
            f"reused_in_changed={len(reused_changed_docs)}, embedded_chunks={len(docs_to_embed)}, "
            f"total_chunks={len(final_docs)}."
        )
    except Exception as e:
        log.error(f"Error during reindexing: {e}")
        return f"Reindexing failed: {e}"


def search_docs(query: str):
    vs = get_vectorstore()
    if vs is None:
        return "No documents indexed. Please run the 'reindex_docs' tool to build the search index."
    
    file_paths = get_file_paths()
    if needs_rebuild(file_paths):
        log.warning("The index is out of date. Consider running 'reindex_docs' for the latest results.")

    results = vs.similarity_search_with_score(query, k=3)
    return [
        Document(
            content=doc.page_content,
            score=float(score),
            source=doc.metadata.get("dl_meta", {})
            .get("origin", {})
            .get("filename") or Path(str(doc.metadata.get("source") or "unknown")).name,
        )
        for doc, score in results
    ]
