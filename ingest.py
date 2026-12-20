import json
from pathlib import Path
from book_tutor.rag import embed, get_collection

PARSED_DIR = Path("data/parsed")


def main():
    collection = get_collection()
    for file in PARSED_DIR.glob("*.pymupdf.jsonl"):
        added = 0
        with file.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if not rec["text"].strip():
                    continue
                collection.upsert(
                    ids=[f"{rec['source']}-p{rec['page']}"],
                    documents=[rec["text"]],
                    embeddings=[embed(rec["text"], "document")],
                    metadatas=[{
                        "source": rec["source"],
                        "page": rec["page"],
                        "title": rec["title"],
                        "parser": rec["parser"],
                    }],
                )
                added += 1
        print(f"{file.name}: {added} slides indexed")
    print(f"Total in collection: {collection.count()}")


if __name__ == "__main__":
    main()