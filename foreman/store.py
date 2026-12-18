import chromadb
from sentence_transformers import SentenceTransformer
from .config import CHROMA_PATH

EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # 384-dim, handles up to 512 tokens
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "   # bge models want this on queries only
_emb = None

def embedder():
    global _emb
    if _emb is None:
        _emb = SentenceTransformer(EMBED_MODEL)
    return _emb

def collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
