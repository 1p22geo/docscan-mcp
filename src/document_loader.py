import logging
from pathlib import Path

import pypdfium2 as pdfium
from rapidocr_onnxruntime import RapidOCR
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
    ENABLE_IMAGE_OCR,
    ENABLE_PDF_PAGE_OCR_FALLBACK,
    PDF_OCR_WEAK_TEXT_THRESHOLD,
    PDF_OCR_MAX_PAGES,
    PDF_OCR_RENDER_SCALE,
    OCR_MIN_CONFIDENCE,
)
from docling_config import get_converter
from langchain_core.documents import Document

log = logging.getLogger(__name__)
_ocr_engine = None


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
        text = (page.extract_text() or "").strip()
        page_text.append(text)
    return page_text


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


def _ocr_image_array(img_array):
    engine = _get_ocr_engine()
    result, _ = engine(img_array)
    return _collect_ocr_text(result)


def _ocr_image_file(path: Path):
    engine = _get_ocr_engine()
    result, _ = engine(str(path))
    return _collect_ocr_text(result)


def _collect_ocr_text(result):
    if not result:
        return ""

    texts = []
    for item in result:
        text = None
        conf = None

        # RapidOCR common shape: [box, text, confidence]
        if isinstance(item, (list, tuple)) and len(item) >= 3 and isinstance(item[1], str):
            text = item[1]
            conf = item[2]
        # Alternate shape: [box, [text, confidence]]
        elif isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], (list, tuple)) and len(item[1]) >= 2:
            text = item[1][0]
            conf = item[1][1]

        if isinstance(text, str) and conf is not None and float(conf) >= OCR_MIN_CONFIDENCE:
            texts.append(text.strip())
    return "\n".join([t for t in texts if t])


def _extract_pdf_with_selective_ocr(path: Path):
    page_texts = _extract_pdf_fast(path)
    if not ENABLE_PDF_PAGE_OCR_FALLBACK:
        return "\n\n".join([t for t in page_texts if t]).strip()

    weak_pages = [idx for idx, txt in enumerate(page_texts) if len(txt.strip()) < PDF_OCR_WEAK_TEXT_THRESHOLD]
    if PDF_OCR_MAX_PAGES > 0:
        weak_pages = weak_pages[:PDF_OCR_MAX_PAGES]
    if not weak_pages:
        return "\n\n".join([t for t in page_texts if t]).strip()

    try:
        pdf = pdfium.PdfDocument(str(path))
        for idx in weak_pages:
            if idx >= len(pdf):
                continue
            page = pdf[idx]
            bmp = page.render(scale=PDF_OCR_RENDER_SCALE)
            arr = bmp.to_numpy()
            ocr_text = _ocr_image_array(arr).strip()
            if ocr_text:
                if page_texts[idx]:
                    page_texts[idx] = f"{page_texts[idx]}\n{ocr_text}"
                else:
                    page_texts[idx] = ocr_text
        pdf.close()
    except Exception as e:
        log.warning(f"Selective PDF OCR fallback failed for {path.name}: {e}")

    return "\n\n".join([t for t in page_texts if t]).strip()


def _append_chunks(docs, content: str, source_path: Path, mimetype: str):
    for chunk in _chunk_text(content):
        docs.append(
            Document(
                page_content=chunk,
                metadata={
                    "source": str(source_path),
                    "dl_meta": {"origin": {"filename": source_path.name, "mimetype": mimetype}},
                },
            )
        )


def load_and_chunk_docs(file_paths):
    log.info(f"Building/Updating database from {len(file_paths)} documents...")
    docs = []
    
    # Separate .txt files if we want to handle them specifically, 
    # but Docling usually handles them well. 
    # Let's try to let Docling handle as much as possible.
    
    docling_files = []
    txt_files = []
    pdf_files = []
    image_files = []
    
    for f in file_paths:
        p = Path(f)
        suffix = p.suffix.lower()
        if suffix == ".txt":
            txt_files.append(p)
        elif suffix == ".pdf":
            pdf_files.append(p)
        elif suffix in {".png", ".jpg", ".jpeg"}:
            image_files.append(p)
        else:
            docling_files.append(str(p))

    if pdf_files:
        log.info(f"Processing {len(pdf_files)} PDF files with fast extraction + selective OCR fallback...")
        fallback_pdf_files = []
        for path in tqdm(pdf_files, desc="PDF fast processing"):
            try:
                content = _extract_pdf_with_selective_ocr(path)
                if not content:
                    fallback_pdf_files.append(str(path))
                    continue
                _append_chunks(docs, content, path, "application/pdf")
            except Exception as e:
                log.warning(f"Fast PDF extraction failed for {path.name}, falling back to Docling: {e}")
                fallback_pdf_files.append(str(path))
        docling_files.extend(fallback_pdf_files)

    if image_files:
        if ENABLE_IMAGE_OCR:
            log.info(f"Processing {len(image_files)} standalone images with OCR...")
            for path in tqdm(image_files, desc="Image OCR processing"):
                try:
                    content = _ocr_image_file(path).strip()
                    if content:
                        _append_chunks(docs, content, path, "image/*")
                    else:
                        docling_files.append(str(path))
                except Exception as e:
                    log.warning(f"Image OCR failed for {path.name}, falling back to Docling: {e}")
                    docling_files.append(str(path))
        else:
            docling_files.extend([str(p) for p in image_files])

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
