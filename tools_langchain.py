
from langchain_core.tools import tool

from tools.arxiv_tool import search_arxiv
from tools.search_tool import search_tavily
from tools.web_fetch import scrape_web


@tool
def arxiv_search(query: str, max_results: int = 5) -> str:
    """Search arXiv for academic papers, authors and abstracts."""
    return search_arxiv(
        query=query,
        max_results=max_results
    )


@tool
def tavily_search(query: str) -> str:
    """Search the web for recent articles and general information."""
    return search_tavily(query=query)


@tool
def web_fetch(url: str) -> str:
    """Fetch and extract text from a webpage or research paper."""
    return scrape_web(url=url)


TOOLS = [
    arxiv_search,
    tavily_search,
    web_fetch
]
