import os
from pathlib import Path

from docling.backend.image_backend import ImageDocumentBackend
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    RapidOcrOptions,
    ThreadedPdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, FormatOption
from docling.pipeline.simple_pipeline import SimplePipeline
from docling.pipeline.threaded_standard_pdf_pipeline import ThreadedStandardPdfPipeline
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_milvus import Milvus

from document import Document

EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
STORE_DIR = Path("store")
DB_PATH = "vectorstore.db"
COLLECTION_NAME = "docscan"

embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL_ID)

def get_vectorstore():
    # Find all documents under store/
    if not STORE_DIR.exists():
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        
    file_paths = [str(p) for p in STORE_DIR.glob("**/*") if p.is_file() and p.suffix.lower() in [".pdf", ".md", ".docx", ".pptx", ".jpg", ".jpeg", ".png"]]
    
    db_file = Path(DB_PATH)
    needs_rebuild = not db_file.exists()
    
    if not needs_rebuild and file_paths:
        db_mtime = db_file.stat().st_mtime
        for fp in file_paths:
            if Path(fp).stat().st_mtime > db_mtime:
                needs_rebuild = True
                break
    
    if (needs_rebuild or not db_file.exists()) and file_paths:
        print(f"Building/Updating database from {len(file_paths)} documents...")
        
        # 1. Use Threaded Options for multi-core speedup
        pipeline_options = ThreadedPdfPipelineOptions()
        pipeline_options.do_ocr = True
        pipeline_options.allow_external_plugins = True
        pipeline_options.ocr_options = RapidOcrOptions()
        pipeline_options.ocr_batch_size = 4  # Process 4 pages in parallel for OCR

        # 2. Use ThreadedStandardPdfPipeline
        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: FormatOption(
                    pipeline_options=pipeline_options,
                    pipeline_cls=ThreadedStandardPdfPipeline,
                    backend=PyPdfiumDocumentBackend,
                ),
                InputFormat.IMAGE: FormatOption(
                    pipeline_options=pipeline_options,
                    pipeline_cls=ThreadedStandardPdfPipeline,
                    backend=ImageDocumentBackend,
                ),
            }
        )

        # 3. Load all documents in one batch
        loader = DoclingLoader(
            file_path=file_paths,
            export_type=ExportType.DOC_CHUNKS,
            chunker=HybridChunker(tokenizer=EMBED_MODEL_ID),
            converter=converter,
        )

        docs = loader.load()
        print(f"Total chunks created: {len(docs)}")

        return Milvus.from_documents(
            documents=docs,
            embedding=embedding,
            collection_name=COLLECTION_NAME,
            connection_args={"uri": DB_PATH},
            index_params={"index_type": "FLAT"},
            drop_old=True,
        )
    elif db_file.exists():
        print("Loading existing database...")
        return Milvus(
            embedding_function=embedding,
            collection_name=COLLECTION_NAME,
            connection_args={"uri": DB_PATH},
            index_params={"index_type": "FLAT"},
        )
    else:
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
