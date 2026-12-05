"""Parse the HTML docs in corpus/, chunk them and index them in Chroma.

Flow: HTML files -> parse -> clean text -> keep structure -> recursive chunking
-> embeddings -> ChromaDB.

Structure is kept before any size-based splitting:
- each function, method, class or attribute entry (<dl class="py ...">) is one
  unit, so a signature stays with its description and version notes;
- each table row is one unit, carrying the column headers, so a cell is never
  separated from what it means;
- the remaining prose of a section is one unit.
Units longer than chunk_size_chars are split recursively (paragraphs, then
lines, then words) with chunk_overlap_chars of overlap. Every piece starts with
the document and section title, and entry pieces also repeat the signature.

Run once before starting the API: python ingest.py
"""

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from bs4 import BeautifulSoup, Tag
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragqa.config import load_config
from ragqa.models import make_embedder
from ragqa.retrieval import chroma_client

HEADINGS = ["h1", "h2", "h3", "h4"]
VERSION_NOTE = re.compile(r"(Added in|Changed in|Deprecated since) version (\d+\.\d+)")


@dataclass
class Chunk:
    chunk_id: str
    text: str
    metadata: dict[str, str]


def clean_text(el: Tag) -> str:
    lines = (" ".join(line.split()) for line in el.get_text().splitlines())
    return "\n".join(line for line in lines if line)


def blocks_text(blocks: list[Tag]) -> str:
    return "\n\n".join(text for text in map(clean_text, blocks) if text)


def table_rows(table: Tag) -> list[str]:
    rows = table.find_all("tr")
    header = [clean_text(cell) for cell in rows[0].find_all(["th", "td"])]
    return [
        "\n".join(f"{name}: {clean_text(cell)}" for name, cell in zip(header, row.find_all(["th", "td"])))
        for row in rows[1:]
    ]


def chunk_page(doc: dict[str, str], soup: BeautifulSoup,
               splitter: RecursiveCharacterTextSplitter) -> list[Chunk]:
    for link in soup.select("a.headerlink"):
        link.decompose()

    chunks: list[Chunk] = []
    used_ids: set[str] = set()

    def add(anchor: str, title: str, kind: str, body: str, signature: str = "") -> None:
        header = f"{doc['name']} — {title}" + (f"\n{signature}" if signature else "")
        for piece in splitter.split_text(body):
            chunk_id = f"{doc['name']}:{anchor}"
            n = 2
            while chunk_id in used_ids:
                chunk_id = f"{doc['name']}:{anchor}:{n}"
                n += 1
            used_ids.add(chunk_id)
            text = f"{header}\n{piece}"
            version_notes = dict.fromkeys(f"{note} {version}" for note, version in VERSION_NOTE.findall(text))
            chunks.append(Chunk(
                chunk_id=chunk_id,
                text=text,
                metadata={
                    "doc": doc["name"],
                    "doc_version": doc["version"],
                    "section": anchor,
                    "title": title,
                    "kind": kind,
                    "url": f"{doc['url']}#{anchor}",
                    "version_notes": "; ".join(version_notes),
                },
            ))

    for section in soup.select("div.body section"):
        anchor = section["id"]
        title = clean_text(section.find(HEADINGS, recursive=False))
        prose: list[Tag] = []
        for child in section.find_all(recursive=False):
            if child.name in HEADINGS or child.name == "section":
                continue
            if child.name == "dl" and "py" in child.get("class", []):
                signatures = child.find_all("dt", recursive=False)
                add(
                    anchor=signatures[0].get("id", anchor),
                    title=title,
                    kind="entry",
                    body=blocks_text(child.find("dd", recursive=False).find_all(recursive=False)),
                    signature="\n".join(map(clean_text, signatures)),
                )
            elif child.name == "table":
                for row in table_rows(child):
                    add(anchor, title, "table_row", row)
            else:
                prose.append(child)
        if prose:
            add(anchor, title, "prose", blocks_text(prose))
    return chunks


def main() -> None:
    cfg = load_config()
    paths = cfg["paths"]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=cfg["chunking"]["chunk_size_chars"],
        chunk_overlap=cfg["chunking"]["chunk_overlap_chars"],
    )
    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    chunks: list[Chunk] = []
    manifest: list[dict[str, Any]] = []
    for doc in cfg["docs"]:
        html = (paths["corpus_dir"] / doc["file"]).read_text(encoding="utf-8")
        doc_chunks = chunk_page(doc, BeautifulSoup(html, "lxml"), splitter)
        chunks.extend(doc_chunks)
        manifest.append({"name": doc["name"], "version": doc["version"], "url": doc["url"],
                         "chunks": len(doc_chunks), "ingested_at": ingested_at})
        print(f"{doc['name']}: {len(doc_chunks)} chunks")

    print(f"Embedding {len(chunks)} chunks...")
    vectors = make_embedder(cfg).embed_documents([c.text for c in chunks])

    client = chroma_client(cfg)
    name = cfg["vector_store"]["collection"]
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    collection = client.create_collection(name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    collection.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[c.metadata for c in chunks],
    )
    paths["manifest_path"].write_text(json.dumps(manifest, indent=2))
    print(f"Stored {collection.count()} chunks in {paths['chroma_path']}")


if __name__ == "__main__":
    main()
