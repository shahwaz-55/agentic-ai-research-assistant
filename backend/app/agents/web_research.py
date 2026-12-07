
from app.services.web_search import search_web


def web_research_node(state: dict) -> dict:
    """
    Research the user's question using external web sources.
    """

    question = state.get("question", "").strip()

    if not question:
        return {
            "web_sources": [],
            "web_search_error": "Research question is empty.",
            "workflow": state.get("workflow", [])
            + ["External web research skipped"],
        }

    try:
        sources = search_web(question, max_results=5)

        return {
            "web_sources": sources,
            "web_search_error": "",
            "workflow": state.get("workflow", [])
            + ["External web research"],
        }

    except Exception as exc:
        return {
            "web_sources": [],
            "web_search_error": str(exc),
            "workflow": state.get("workflow", [])
            + ["External web research unavailable"],
        }
