from pathlib import Path
import os


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


EMBED_MODEL_ID = os.getenv("DOCSCAN_EMBED_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_BATCH_SIZE = int(os.getenv("DOCSCAN_EMBED_BATCH_SIZE", "512"))
EMBED_MAX_SEQ_LENGTH = int(os.getenv("DOCSCAN_EMBED_MAX_SEQ_LENGTH", "256"))
EMBED_CPU_THREADS = int(os.getenv("DOCSCAN_EMBED_CPU_THREADS", "0"))
TEXT_CHUNK_SIZE = int(os.getenv("DOCSCAN_TEXT_CHUNK_SIZE", "800"))
TEXT_CHUNK_OVERLAP = int(os.getenv("DOCSCAN_TEXT_CHUNK_OVERLAP", "80"))

ENABLE_IMAGE_OCR = _env_bool("DOCSCAN_ENABLE_IMAGE_OCR", True)
ENABLE_PDF_PAGE_OCR_FALLBACK = _env_bool("DOCSCAN_ENABLE_PDF_PAGE_OCR_FALLBACK", True)
PDF_OCR_WEAK_TEXT_THRESHOLD = int(os.getenv("DOCSCAN_PDF_OCR_WEAK_TEXT_THRESHOLD", "80"))
PDF_OCR_MAX_PAGES = int(os.getenv("DOCSCAN_PDF_OCR_MAX_PAGES", "0"))
PDF_OCR_RENDER_SCALE = float(os.getenv("DOCSCAN_PDF_OCR_RENDER_SCALE", "1.25"))
OCR_MIN_CONFIDENCE = float(os.getenv("DOCSCAN_OCR_MIN_CONFIDENCE", "0.35"))

STORE_DIR = Path("store")
DB_PATH = "vectorstore.db"
