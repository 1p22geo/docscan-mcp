import os
from pathlib import Path
from tempfile import mkdtemp

from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    RapidOcrOptions,
    ThreadedPdfPipelineOptions,
)
from docling.document_converter import DocumentConverter, FormatOption
from docling.pipeline.threaded_standard_pdf_pipeline import ThreadedStandardPdfPipeline
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_milvus import Milvus

from document import Document

EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
# Processing multiple files at once is much faster
FILE_PATHS = ["https://arxiv.org/pdf/2408.09869", "https://arxiv.org/pdf/2306.07303"]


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
        )
    }
)

# 3. Load all documents in one batch
loader = DoclingLoader(
    file_path=FILE_PATHS,
    export_type=ExportType.DOC_CHUNKS,
    chunker=HybridChunker(tokenizer=EMBED_MODEL_ID),
    converter=converter,
)

print(f"Starting parallel processing of {len(FILE_PATHS)} documents...")
docs = loader.load()
print(f"Total chunks created: {len(docs)}")

embedding = HuggingFaceEmbeddings(model_name=EMBED_MODEL_ID)

milvus_uri = str(Path(mkdtemp()) / "docling.db")
vectorstore = Milvus.from_documents(
    documents=docs,
    embedding=embedding,
    collection_name="docscan",
    connection_args={"uri": milvus_uri},
    index_params={"index_type": "FLAT"},
    drop_old=True,
)

# Search example
query = "What is the main topic of these papers?"
matching_docs = vectorstore.similarity_search_with_score(query, k=3)

print(f"\nTop 3 results for query: '{query}'")
for doc, score in matching_docs:
    source = (
        doc.metadata.get("dl_meta", {}).get("origin", {}).get("filename", "unknown")
    )
    print(
        f"\n[Score: {score:.4f}][Source: {source}] Content: {doc.page_content[:200]}..."
    )


def search_docs(query: str):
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
