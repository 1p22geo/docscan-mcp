from pathlib import Path
import os

EMBED_MODEL_ID = os.getenv("DOCSCAN_EMBED_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_BATCH_SIZE = int(os.getenv("DOCSCAN_EMBED_BATCH_SIZE", "512"))
EMBED_MAX_SEQ_LENGTH = int(os.getenv("DOCSCAN_EMBED_MAX_SEQ_LENGTH", "256"))
EMBED_CPU_THREADS = int(os.getenv("DOCSCAN_EMBED_CPU_THREADS", "0"))
TEXT_CHUNK_SIZE = int(os.getenv("DOCSCAN_TEXT_CHUNK_SIZE", "800"))
TEXT_CHUNK_OVERLAP = int(os.getenv("DOCSCAN_TEXT_CHUNK_OVERLAP", "80"))
STORE_DIR = Path("store")
DB_PATH = "vectorstore.db"
