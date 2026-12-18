import pickle
import numpy as np
from sentence_transformers import CrossEncoder
from .config import DATA
from .ingest import tokenize
from .store import QUERY_PREFIX, collection, embedder

_reranker, _bm = None, None

def _load():
    global _reranker, _bm
    if _reranker is None:
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    if _bm is None:
        with open(DATA / "bm25.pkl", "rb") as f:
            _bm = pickle.load(f)
    return _reranker, _bm

def _allowed(meta, equipment_type, doc_types):
    if equipment_type and meta["equipment_type"] not in (equipment_type, "general"):
        return False
    return not doc_types or meta["doc_type"] in doc_types

def search(query, equipment_type=None, doc_types=None, k=5, mode="hybrid_rerank"):
    """mode: 'vector', 'hybrid' or 'hybrid_rerank' (the last two are for comparing in evals)."""
    reranker, bm = _load()
    col = collection()
    conds = []
    if equipment_type:
        conds.append({"equipment_type": {"$in": [equipment_type, "general"]}})
    if doc_types:
        conds.append({"doc_type": {"$in": list(doc_types)}})
    where = None if not conds else conds[0] if len(conds) == 1 else {"$and": conds}

    q = embedder().encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    vec_ids = col.query(query_embeddings=[q], n_results=20, where=where)["ids"][0]

    if mode == "vector":
        cand = vec_ids[:k]
    else:
        scores = bm["bm25"].get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:200]
        bm_ids = [bm["ids"][i] for i in top if _allowed(bm["metas"][i], equipment_type, doc_types)][:20]
        fused = {}
        for ranked in (vec_ids, bm_ids):                 # reciprocal rank fusion
            for rank, cid in enumerate(ranked):
                fused[cid] = fused.get(cid, 0) + 1 / (60 + rank)
        cand = sorted(fused, key=fused.get, reverse=True)[:20 if mode == "hybrid_rerank" else k]

    got = col.get(ids=cand, include=["documents", "metadatas"])
    hits = [{"id": i, "text": d, **m} for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])]
    hits.sort(key=lambda h: cand.index(h["id"]))        # Chroma's get() doesn't keep order
    if mode == "hybrid_rerank":
        for h, s in zip(hits, reranker.predict([(query, h["text"]) for h in hits])):
            h["score"] = float(s)
        hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:k]