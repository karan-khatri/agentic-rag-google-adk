import json
from book_tutor.rag import search

for r in search("How many credits are required per month?", k=3):
    print(json.dumps({k: v for k, v in r.items() if k != "text"}, ensure_ascii=False))
    print(r["text"][:200], "\n---")