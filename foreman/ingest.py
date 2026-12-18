import csv
import hashlib
import re
import pickle
import re
from datetime import datetime
import pymupdf4llm
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from .config import DATA, DOCS
from .db import get_conn
from .store import collection, embedder

size_splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)

def tokenize(text):
    return re.findall(r"[a-z0-9][a-z0-9\-\.]*", text.lower())

def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_pages(path):
    if path.suffix.lower() == ".pdf":
        pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
        return [(i + 1, p["text"]) for i, p in enumerate(pages)]
    return [(1, path.read_text(encoding="utf-8"))]

HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4"), ("#####", "h5"), ("######", "h6")]
header_splitter = MarkdownHeaderTextSplitter(HEADERS, strip_headers=False)

LEGAL = re.compile(r"all rights reserved|limited warranty|warranty coverage|trademark|end user licen", re.I)
DOT_LEADER = re.compile(r"\.{5,}")
JUNK_HEADING = re.compile(r"^(table of )?contents$|^index$", re.I)

def clean_heading(h):
    return re.sub(r"[*_`]+", "", h).strip()          # remove Markdown bold/italic/code marks

def is_junk(text):
    if LEGAL.search(text):                            # copyright, warranty, licence pages
        return True
    if len(DOT_LEADER.findall(text)) >= 3:            # table of contents / index lines like "Coolant ....... 412"
        return True
    return False

def chunk_document(row, path):
    chunks, skipped = [], 0
    last_heading = "(no heading)"                     # carried across pages
    for page, text in load_pages(path):
        # drop copyright footer lines that repeat on every page
        text = "\n".join(line for line in text.splitlines() if not line.lstrip("# ").startswith("©"))
        for section in header_splitter.split_text(text):
            parts = [clean_heading(v) for v in section.metadata.values() if clean_heading(v)]
            heading = " > ".join(parts) if parts else last_heading
            last_heading = heading
            for piece in size_splitter.split_text(section.page_content):
                if len(piece.strip()) < 50:
                    continue
                if is_junk(piece) or JUNK_HEADING.search(heading.split(" > ")[-1]):
                    skipped += 1
                    continue
                chunks.append({
                    "id": f"{row['doc_id']}-p{page}-{len(chunks)}",
                    "text": piece,
                    "embed_text": f"{row['title']} | {heading}\n{piece}",
                    "meta": {"doc_id": row["doc_id"], "title": row["title"], "doc_type": row["doc_type"],
                             "equipment_type": row["equipment_type"], "model": row["model"],
                             "section": heading[:200], "page": page, "source_url": row["source_url"]},
                })
    if skipped:
        print(f"  skipped {skipped} junk chunks in {row['doc_id']}")
    return chunks

def build_bm25(col):
    data = col.get(include=["documents", "metadatas"])
    corpus = [f"{m['title']} {m['section']} {d}" for d, m in zip(data["documents"], data["metadatas"])]
    with open(DATA / "bm25.pkl", "wb") as f:
        pickle.dump({"ids": data["ids"], "metas": data["metadatas"],
                     "bm25": BM25Okapi([tokenize(t) for t in corpus])}, f)

def ingest():
    col, emb = collection(), embedder()
    with open(DOCS / "manifest.csv", newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    with get_conn() as conn:
        logged = {r["doc_id"]: r["sha256"] for r in conn.execute("SELECT doc_id, sha256 FROM ingest_log")}
        current = set()
        for row in manifest:
            path = DOCS / str(row["file"])
            current.add(row["doc_id"])
            h = file_hash(path)
            if logged.get(row["doc_id"]) == h:
                print("unchanged:", row["doc_id"])
                continue
            col.delete(where={"doc_id": row["doc_id"]})      # remove the old version's chunks
            chunks = chunk_document(row, path)
            if not chunks:
                print("WARNING no text extracted (scanned PDF?):", row["doc_id"])
                continue
            vecs = emb.encode([c["embed_text"] for c in chunks], normalize_embeddings=True, batch_size=32)
            for i in range(0, len(chunks), 500):
                b = chunks[i:i + 500]
                col.add(ids=[c["id"] for c in b], documents=[c["text"] for c in b],
                        metadatas=[c["meta"] for c in b], embeddings=vecs[i:i + 500].tolist())
            conn.execute("INSERT OR REPLACE INTO ingest_log VALUES (?, ?, ?, ?, ?)",
                         (row["doc_id"], row["file"], h, len(chunks), datetime.now().isoformat()))
            print(f"ingested: {row['doc_id']} ({len(chunks)} chunks)")
        for doc_id in set(logged) - current:                  # removed from the manifest
            col.delete(where={"doc_id": doc_id})
            conn.execute("DELETE FROM ingest_log WHERE doc_id = ?", (doc_id,))
            print("removed:", doc_id)
    build_bm25(col)

if __name__ == "__main__":
    ingest()
