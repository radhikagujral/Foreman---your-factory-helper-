import random
import re
from collections import Counter
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # find foreman even without `pip install -e .`

from foreman.store import collection

col = collection()
r = col.get(include=["documents", "metadatas"])
docs, metas = r["documents"], r["metadatas"]

print("total chunks:", len(docs))
print("chunks per document:", Counter(m["doc_id"] for m in metas))
print("no heading:", sum(m["section"] == "(no heading)" for m in metas))
print("table-of-contents style (dot leaders):", sum(len(re.findall(r"\.{5,}", d)) >= 3 for d in docs))
print("legal / copyright:", sum(bool(re.search(r"all rights reserved|warranty|trademark", d, re.I)) for d in docs))

print("\n=== 5 random chunks ===")
for i in random.sample(range(len(docs)), 5):
    print("---", metas[i]["doc_id"], "|", metas[i]["section"], "| page", metas[i]["page"])
    print(docs[i][:300])
lengths = [len(d) for d in docs]
print("average chunk length (chars):", round(sum(lengths) / len(lengths)))
print("very short chunks (< 200 chars):", sum(l < 200 for l in lengths))
print("contents/index headings:", sum(bool(re.search(r"contents|index", m["section"], re.I)) for m in metas))
