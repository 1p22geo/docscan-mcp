from fastmcp import FastMCP
import loader
import logging

logging.basicConfig(level=logging.DEBUG)
log = logging.getLogger(__name__) 

mcp = FastMCP("docscan")


@mcp.tool
def search_docs(query: str):
    """Search the document collection for relevant chunks"""
    return loader.search_docs(query)


if __name__ == "__main__":
    mcp.run()
