import os
import dotenv

dotenv.load_dotenv()

from ddgs import DDGS
from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from .rag import search, list_sources

# The only domain-specific line: what the knowledge base contains.
KB_DESCRIPTION = "official University of Florence (UNIFI) documents for students, mostly in Italian"
MAX_DISTANCE = 0.95   # re-measure with eval_retrieval.py whenever you add documents


def list_documents() -> dict:
    """Lists the names of all documents in the knowledge base.

    Use it when the user asks what you know about, or to pick a document for search_documents.
    """
    try:
        return {"status": "success", "documents": list_sources()}
    except Exception as e:
        return {"status": "error", "error_message": str(e)}


def search_documents(query: str, source: str = "") -> dict:
    """Searches the knowledge base for passages relevant to the query.

    Args:
        query: A short search query with specific keywords, ideally in the documents' language.
        source: Optional. An exact document name from list_documents, to search only that
            document. Leave empty to search all documents.

    Returns:
        status "success" with passages (document, page, title, text), or
        status "no_relevant_results" if nothing matches well enough.
    """
    try:
        results = [
            r for r in search(query, k=5, source=source or None)
            if r["distance"] <= MAX_DISTANCE
        ]
    except Exception as e:
        return {"status": "error", "error_message": str(e)}

    if not results:
        return {"status": "no_relevant_results"}
    return {
        "status": "success",
        "passages": [
            {"document": r["source"], "page": r["page"], "title": r["title"], "text": r["text"]}
            for r in results
        ],
    }


def web_search(query: str) -> dict:
    """Searches the web. Use only when the knowledge base has no relevant results.

    Args:
        query: What to search for.

    Returns:
        A dict with up to 5 results (title, url, snippet), or an error.
    """
    try:
        results = DDGS().text(query, max_results=5)
        return {
            "status": "success",
            "results": [{"title": r["title"], "url": r["href"], "snippet": r["body"]} for r in results],
        }
    except Exception as e:
        return {"status": "error", "error_message": str(e)}


root_agent = Agent(
    model=LiteLlm(
        model="openai/gpt-6-luna",
        api_base="https://api.experientiallabs.ai/v1",
        api_key=os.environ["EXPLABS_API_KEY"],
    ),
    name="document_assistant",
    description=f"Answers questions using a knowledge base of {KB_DESCRIPTION}.",
    instruction=(
        f"You answer questions using a knowledge base of {KB_DESCRIPTION}.\n"
        "1. For every question, call search_documents first. If the user asks what you know "
        "about, call list_documents.\n"
        "2. If it returns no_relevant_results, call search_documents ONE more time with a "
        "rephrased query: different keywords, in the documents' language.\n"
        "3. If it still finds nothing, call web_search. Start that answer with "
        '"Not in the documents — from the web:" and list the URLs you used.\n'
        "4. Answer ONLY from the passages or web results. Cite every fact as "
        "(document name, p. N). Never guess.\n"
        "5. Reply in the same language the user writes in."
    ),
    tools=[list_documents, search_documents, web_search],
)