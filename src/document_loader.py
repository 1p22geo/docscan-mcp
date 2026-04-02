import logging
from pathlib import Path

from pypdf import PdfReader
from tqdm import tqdm
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from config import (
    EMBED_MODEL_ID,
    EMBED_MAX_SEQ_LENGTH,
    TEXT_CHUNK_OVERLAP,
    TEXT_CHUNK_SIZE,
)
from docling_config import get_converter
from langchain_core.documents import Document

log = logging.getLogger(__name__)


def _chunk_text(content: str, chunk_size: int = TEXT_CHUNK_SIZE, overlap: int = TEXT_CHUNK_OVERLAP):
    text = content.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        end = min(len(text), start + chunk_size)
        window = text[start:end]
        if end < len(text):
            split_idx = window.rfind("\n\n")
            if split_idx < int(chunk_size * 0.5):
                split_idx = max(window.rfind(". "), window.rfind("\n"))
            if split_idx > 0:
                end = start + split_idx + 1
                window = text[start:end]
        cleaned = window.strip()
        if cleaned:
            chunks.append(cleaned)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _extract_pdf_fast(path: Path):
    reader = PdfReader(str(path))
    page_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            page_text.append(text)
    return "\n\n".join(page_text).strip()


def load_and_chunk_docs(file_paths):
    log.info(f"Building/Updating database from {len(file_paths)} documents...")
    docs = []
    
    # Separate .txt files if we want to handle them specifically, 
    # but Docling usually handles them well. 
    # Let's try to let Docling handle as much as possible.
    
    docling_files = []
    txt_files = []
    pdf_files = []
    
    for f in file_paths:
        p = Path(f)
        suffix = p.suffix.lower()
        if suffix == ".txt":
            txt_files.append(p)
        elif suffix == ".pdf":
            pdf_files.append(p)
        else:
            docling_files.append(str(p))

    if pdf_files:
        log.info(f"Processing {len(pdf_files)} PDF files with fast extractor...")
        fallback_pdf_files = []
        for path in tqdm(pdf_files, desc="PDF fast processing"):
            try:
                content = _extract_pdf_fast(path)
                if not content:
                    fallback_pdf_files.append(str(path))
                    continue
                for chunk in _chunk_text(content):
                    docs.append(
                        Document(
                            page_content=chunk,
                            metadata={
                                "source": str(path),
                                "dl_meta": {
                                    "origin": {"filename": path.name, "mimetype": "application/pdf"}
                                },
                            },
                        )
                    )
            except Exception as e:
                log.warning(f"Fast PDF extraction failed for {path.name}, falling back to Docling: {e}")
                fallback_pdf_files.append(str(path))
        docling_files.extend(fallback_pdf_files)

    if docling_files:
        log.info(f"Processing {len(docling_files)} files with Docling...")
        tokenizer = HuggingFaceTokenizer.from_pretrained(
            model_name=EMBED_MODEL_ID,
            trust_remote_code=True,
            model_max_length=EMBED_MAX_SEQ_LENGTH if EMBED_MAX_SEQ_LENGTH > 0 else 256,
        )
        loader = DoclingLoader(
            file_path=docling_files,
            export_type=ExportType.DOC_CHUNKS,
            chunker=HybridChunker(
                tokenizer=tokenizer,
                max_tokens=EMBED_MAX_SEQ_LENGTH if EMBED_MAX_SEQ_LENGTH > 0 else 256,
            ),
            converter=get_converter(),
        )
        # We use a progress bar for the lazy_load if there are many files
        for chunk in tqdm(loader.lazy_load(), desc="Docling processing", total=None):
            docs.append(chunk)

    if txt_files:
        log.info(f"Processing {len(txt_files)} text files...")
        for path in tqdm(txt_files, desc="Text processing"):
            try:
                try:
                    content = path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    content = path.read_text(encoding="latin-1")

                for p in _chunk_text(content, chunk_size=TEXT_CHUNK_SIZE, overlap=TEXT_CHUNK_OVERLAP):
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
                log.error(f"Error loading {path}: {e}")

    log.info(f"Total chunks created: {len(docs)}")
    return docs
