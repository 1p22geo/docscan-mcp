from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from docling.chunking import HybridChunker
from config import EMBED_MODEL_ID
from docling_config import get_converter
from tqdm import tqdm
from langchain_core.documents import Document
from pathlib import Path


def load_and_chunk_docs(file_paths):
    print(f"Building/Updating database from {len(file_paths)} documents...")
    docs = []
    
    # Process each file individually to provide clear progress feedback
    for path_str in tqdm(file_paths, desc="Processing documents"):
        path = Path(path_str)
        if path.suffix.lower() == ".txt":
            # Handle .txt files as plain text
            try:
                try:
                    content = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    content = path.read_text(encoding="latin-1")
                
                # Simple paragraph-based chunking for .txt files
                paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
                for p in paragraphs:
                    docs.append(
                        Document(
                            page_content=p,
                            metadata={
                                "source": str(path),
                                "dl_meta": {
                                    "origin": {
                                        "filename": path.name,
                                        "mimetype": "text/plain",
                                    }
                                },
                            },
                        )
                    )
            except Exception as e:
                print(f"Error loading {path}: {e}")
        else:
            loader = DoclingLoader(
                file_path=[str(path)], # Wrap path in a list for the loader
                export_type=ExportType.DOC_CHUNKS,
                chunker=HybridChunker(tokenizer=EMBED_MODEL_ID),
                converter=get_converter(),
            )
            # Use lazy_load to start receiving chunks as they are created
            for chunk in loader.lazy_load():
                docs.append(chunk)

    print(f"Total chunks created: {len(docs)}")
    return docs
