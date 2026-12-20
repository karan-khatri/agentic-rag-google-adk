from pathlib import Path
import chromadb
import ollama

EMBED_MODEL = "bge-m3"   # multilingual; no query/document prefixes needed
DB_DIR = Path(__file__).resolve().parent.parent / "chroma_db"
COLLECTION = "documents"

# Some embedding models expect task prefixes; bge-m3 does not.
PREFIXES = {
    "nomic-embed-text": {"document": "search_document: ", "query": "search_query: "},
}


def embed(text: str, kind: str) -> list[float]:
    """kind is 'document' when indexing, 'query' when searching."""
    prefix = PREFIXES.get(EMBED_MODEL, {}).get(kind, "")
    return ollama.embed(model=EMBED_MODEL, input=prefix + text)["embeddings"][0]


def get_collection():
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(COLLECTION)


def search(query: str, k: int = 5, source: str | None = None) -> list[dict]:
    where = {"source": source} if source else None
    res = get_collection().query(
        query_embeddings=[embed(query, "query")], n_results=k, where=where
    )
    return [
        {"text": doc, **meta, "distance": round(dist, 3)}
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def list_sources() -> list[str]:
    metas = get_collection().get(include=["metadatas"])["metadatas"]
    return sorted({m["source"] for m in metas})