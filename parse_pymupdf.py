import json
import re
from collections import Counter
from pathlib import Path
import pymupdf

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/parsed")

def footer_key(text: str) -> str:
    """Same footer with a different page number at the end -> same key."""
    return re.sub(r"\s*\d+$", "", text).strip()


def clean(pages: list[dict]) -> list[dict]:
    counts = Counter(
        footer_key(b["text"]) for p in pages for b in p["blocks"] if b["type"] == "text"
    )
    for p in pages:
        p["blocks"] = [
            b for b in p["blocks"]
            if b["type"] == "image"
            or (counts[footer_key(b["text"])] <= len(pages) / 2 and not b["text"].isdigit())
        ]
        text_blocks = [b for b in p["blocks"] if b["type"] == "text"]
        p["title"] = max(text_blocks, key=lambda b: b["font_size"])["text"] if text_blocks else ""
        p["text"] = "\n".join(b["text"] for b in text_blocks)
    return pages


def parse_pdf(path: Path) -> list[dict]:
    doc = pymupdf.open(path)
    pages = []
    for page in doc:
        blocks = []
        for b in page.get_text("dict")["blocks"]:
            bbox = [round(v, 1) for v in b["bbox"]]

            if b["type"] == 1:                       # image block
                blocks.append({"type": "image", "bbox": bbox})
                continue

            spans = [s for line in b["lines"] for s in line["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = "\n".join(
                "".join(s["text"] for s in line["spans"]) for line in b["lines"]
            ).strip()
            blocks.append({
                "type": "text",
                "bbox": bbox,
                "text": text,
                "font_size": round(max(s["size"] for s in spans), 1),
                "bold": any(s["flags"] & 16 for s in spans),   # bit 4 = bold
            })

        text_blocks = [b for b in blocks if b["type"] == "text"]
        title = max(text_blocks, key=lambda b: b["font_size"])["text"] if text_blocks else ""

        pages.append({
            "source": path.name,
            "page": page.number + 1,
            "width": page.rect.width,
            "height": page.rect.height,
            "title": title,
            "text": "\n".join(b["text"] for b in text_blocks),
            "blocks": blocks,
            "parser": "pymupdf",
        })
    return pages


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pdf in RAW_DIR.glob("*.pdf"):
        pages = parse_pdf(pdf)
        pages = clean(pages)
        out = OUT_DIR / f"{pdf.stem}.pymupdf.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for p in pages:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        empty = sum(1 for p in pages if not p["text"])
        print(f"{pdf.name}: {len(pages)} pages, {empty} empty -> {out}")


if __name__ == "__main__":
    main()