from pathlib import Path
from config import DB_PATH
from document import Document
from file_utils import get_file_paths, needs_rebuild
from document_loader import load_and_chunk_docs
from vectorstore import get_existing_vectorstore, create_vectorstore


def get_vectorstore():
    file_paths = get_file_paths()
    if needs_rebuild(file_paths) and file_paths:
        docs = load_and_chunk_docs(file_paths)
        return create_vectorstore(docs)
    if Path(DB_PATH).exists():
        print("Loading existing database...")
        return get_existing_vectorstore()
    print("No documents found and no database exists.")
    return None


vectorstore = get_vectorstore()


def search_docs(query: str):
    if vectorstore is None:
        return []
    results = vectorstore.similarity_search_with_score(query, k=3)
    return [
        Document(
            content=doc.page_content,
            score=score,
            source=doc.metadata.get("dl_meta", {})
            .get("origin", {})
            .get("filename", "unknown"),
        )
        for doc, score in results
    ]
