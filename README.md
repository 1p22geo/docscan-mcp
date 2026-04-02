# DocScan MCP Server

DocScan is a Model Context Protocol (MCP) server that allows you to scan, index, and search through your local documents using advanced document understanding (via Docling) and local vector search.

## Features

- **Multi-format Support**: Parses PDF, DOCX, PPTX, XLSX, HTML, Markdown, and more.
- **Image Support (Performance-first)**: OCRs standalone images and selectively OCRs weak/empty-text PDF pages.
- **Advanced PDF Parsing**: Uses [Docling](https://github.com/DS4SD/docling) for high-fidelity document understanding, including tables and complex layouts.
- **Vector Search**: Indexes document chunks into a local persistent vector index for semantic search.
- **Asynchronous Indexing**: Decouples indexing from searching to prevent timeouts on large document sets.
- **MCP Integration**: Exposes `search_docs` and `reindex_docs` tools.

## Setup

### Prerequisites

- Python 3.14+
- `uv` (recommended for dependency management)

### Installation

1. Clone this repository.
2. Install dependencies:
   ```bash
   uv sync
   ```

### Adding Documents

Place the documents you want to index into the `store/` directory. Supported formats include:
- `.pdf`, `.docx`, `.pptx`, `.xlsx`
- `.md`, `.txt`, `.html`
- `.png`, `.jpg`, `.jpeg` (via OCR)

## Usage

### Running the Server

You can run the server directly:
```bash
uv run src/main.py
```

### Indexing Documents

Before you can search, you must build the index. Use the `reindex_docs` tool from your MCP client. This only needs to be done once or when you add/change files.
**Note**: Large documents (like some PDFs) may take a few minutes to process.

`reindex_docs` is incremental: it persists a manifest (`vectorstore.db.manifest.json`) and only reprocesses files whose size/mtime changed, reuses unchanged chunks and embeddings, and removes deleted files from the index.

### Performance Tuning (CPU)

You can tune indexing speed via environment variables:

- `DOCSCAN_EMBED_MODEL_ID` (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `DOCSCAN_EMBED_BATCH_SIZE` (default: `512`)
- `DOCSCAN_EMBED_MAX_SEQ_LENGTH` (default: `256`)
- `DOCSCAN_EMBED_CPU_THREADS` (default: `0`, let runtime decide)
- `DOCSCAN_TEXT_CHUNK_SIZE` (default: `800`)
- `DOCSCAN_TEXT_CHUNK_OVERLAP` (default: `80`)
- `DOCSCAN_ENABLE_IMAGE_OCR` (default: `true`)
- `DOCSCAN_ENABLE_PDF_PAGE_OCR_FALLBACK` (default: `true`)
- `DOCSCAN_PDF_OCR_WEAK_TEXT_THRESHOLD` (default: `80`)
- `DOCSCAN_PDF_OCR_MAX_PAGES` (default: `0`, unlimited weak pages)
- `DOCSCAN_PDF_OCR_RENDER_SCALE` (default: `1.25`)
- `DOCSCAN_OCR_MIN_CONFIDENCE` (default: `0.35`)

Example:

```bash
DOCSCAN_EMBED_BATCH_SIZE=1024 DOCSCAN_EMBED_CPU_THREADS=12 uv run src/main.py
```

### Searching Documents

Use the `search_docs` tool with a natural language query.

### Configuring for Claude Desktop

Add the following to your Claude Desktop configuration:

```json
{
  "mcpServers": {
    "docscan": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/docscan",
        "run",
        "src/main.py"
      ]
    }
  }
}
```

## How it Works

1. **Scanning**: The server monitors the `store/` directory.
2. **Indexing (`reindex_docs`)**: It parses documents with fast paths first: text extraction, standalone image OCR, and selective OCR fallback for weak PDF pages. Chunks are embedded using `sentence-transformers` and stored in local index files (`vectorstore.db`, `vectorstore.db.vectors.npy`, `vectorstore.db.metadata.jsonl`).
3. **Search (`search_docs`)**: Performs a similarity search against the indexed chunks and returns the most relevant sections with their sources and scores.

## Development

- `src/main.py`: Entry point and MCP tool definitions.
- `src/loader.py`: Orchestrates loading and searching.
- `src/document_loader.py`: Handles document parsing and chunking.
- `src/vectorstore.py`: Manages the local persistent vector index.
- `src/config.py`: Configuration constants.
