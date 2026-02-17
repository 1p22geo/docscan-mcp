from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from docling.chunking import HybridChunker
from config import EMBED_MODEL_ID
from docling_config import get_converter


def load_and_chunk_docs(file_paths):
    print(f"Building/Updating database from {len(file_paths)} documents...")
    loader = DoclingLoader(
        file_path=file_paths,
        export_type=ExportType.DOC_CHUNKS,
        chunker=HybridChunker(tokenizer=EMBED_MODEL_ID),
        converter=get_converter(),
    )
    docs = loader.load()
    print(f"Total chunks created: {len(docs)}")
    return docs
