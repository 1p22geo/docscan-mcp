from pathlib import Path
from config import STORE_DIR, DB_PATH


def get_file_paths():
    if not STORE_DIR.exists():
        STORE_DIR.mkdir(parents=True, exist_ok=True)
    return [
        str(p)
        for p in STORE_DIR.glob("**/*")
        if p.is_file()
        and p.suffix.lower()
        in [".pdf", ".md", ".docx", ".pptx", ".jpg", ".jpeg", ".png", ".txt"]
    ]


def needs_rebuild(file_paths):
    db_file = Path(DB_PATH)
    if not db_file.exists():
        return True
    if not file_paths:
        return False
    db_mtime = db_file.stat().st_mtime
    for fp in file_paths:
        if Path(fp).stat().st_mtime > db_mtime:
            return True
    return False
