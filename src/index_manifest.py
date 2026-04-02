import hashlib
import json
from pathlib import Path

from config import DB_PATH

MANIFEST_PATH = Path(f"{DB_PATH}.manifest.json")


def file_signature(path: str):
    p = Path(path)
    stat = p.stat()
    return {
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def file_id(path: str):
    return hashlib.sha1(path.encode("utf-8", errors="ignore")).hexdigest()


def load_manifest():
    if not MANIFEST_PATH.exists():
        return {"version": 1, "files": {}, "chunks": {}}
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "files" not in data or "chunks" not in data:
        return {"version": 1, "files": {}, "chunks": {}}
    return data


def save_manifest(data):
    payload = {
        "version": 1,
        "files": data.get("files", {}),
        "chunks": data.get("chunks", {}),
    }
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=True)

