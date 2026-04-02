from fastmcp import FastMCP
import loader
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__) 

mcp = FastMCP("docscan")


@mcp.tool
def search_docs(query: str):
    """Search the document collection for relevant chunks. If the index is missing, you must run reindex_docs first."""
    return loader.search_docs(query)


@mcp.tool
def reindex_docs():
    """Build or rebuild the document search index from files in the 'store/' directory. This may take a few minutes for large documents."""
    return loader.reindex_docs()


if __name__ == "__main__":
    mcp.run()
