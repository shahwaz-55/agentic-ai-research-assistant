
import re
import html

from tavily import TavilyClient

from app.config import settings



def clean_source_content(content: str) -> str:
    """
    Clean HTML comments, entities, Markdown artifacts,
    and unnecessary whitespace from web source content.
    """

    if not content:
        return ""

    content = html.unescape(content)

    # Remove HTML comments and tags
    content = re.sub(r"<!--.*?-->", " ", content, flags=re.DOTALL)
    content = re.sub(r"<[^>]+>", " ", content)

    # Normalize escaped Markdown headings
    content = re.sub(r"\\(#{1,6})\s*", r"\1 ", content)

    # Remove heading markers
    content = re.sub(r"#{1,6}\s*", "", content)

    # Normalize escaped numbered lists: 2\. -> 2.
    content = re.sub(r"\\(\d+)\\\.", r"\1.", content)

    # Normalize escaped bullet markers
    content = re.sub(r"\\-\s*", "• ", content)

    # Remove Markdown formatting
    content = re.sub(r"(\*\*|__|\*|_|~~)", "", content)

    # Remove unnecessary escape characters
    content = content.replace("\\", "")

    # Normalize whitespace
    content = re.sub(r"\s+", " ", content)

    return content.strip()



def search_web(query: str, max_results: int = 5) -> list[dict]:
    """
    Search the web and return normalized, cleaned source results.
    Supports authenticated and keyless Tavily search.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not 1 <= max_results <= 10:
        raise ValueError("max_results must be between 1 and 10.")

    client = (
        TavilyClient(api_key=settings.tavily_api_key)
        if settings.tavily_api_key
        else TavilyClient()
    )

    response = client.search(
        query=query.strip(),
        max_results=max_results,
        search_depth="basic",
    )

    results = []

    for item in response.get("results", []):
        results.append(
            {
                "title": clean_source_content(item.get("title", "")),
                "url": item.get("url", ""),
                "content": clean_source_content(item.get("content", "")),
                "score": item.get("score", 0.0),
            }
        )

    return results
