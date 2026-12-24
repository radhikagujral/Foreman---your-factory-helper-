# script for scoring retreival 
"""RAG evaluation for Foreman.

Retrieval: hit@1 and hit@5 for three search modes (vector, hybrid, hybrid + re-ranker).
Generation (optional, uses the LLM): faithfulness of answers and correct refusals.

Run from the project root:
    python evals/eval_rag.py            # retrieval + generation
    python evals/eval_rag.py --no-llm   # retrieval only (free, no API calls)
"""
import argparse
import csv
import json
import re
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # find foreman even without `pip install -e .`

from foreman.answer import SYSTEM, client, format_passages
from foreman.config import LLM_MODEL
from foreman.retrieve import search

EVALS = Path(__file__).resolve().parent
MODES = ["vector", "hybrid", "hybrid_rerank"]
EQUIPMENT = "cnc_milling"

JUDGE = """You check whether an ANSWER is supported by the PASSAGES.
Split the ANSWER into its individual factual claims. Ignore citations like [1], greetings and headings.
For each claim, decide whether the PASSAGES support it.
Return JSON only: {"claims": [{"claim": "...", "supported": true}]}"""


def norm(s):
    """Lower-case, drop Markdown symbols and collapse spaces, so formatting doesn't break matching."""
    s = re.sub(r"[*_`#|]", " ", (s or "").lower())
    return re.sub(r"\s+", " ", s).strip()


def is_hit(hit, row):
    """A hit = right document AND the expected keyword appears in the chunk text or its section."""
    return (hit["doc_id"] == row["expected_doc_id"]
            and norm(row["expected_keyword"]) in norm(hit["text"] + " " + hit["section"]))


def retrieval_eval(rows):
    answerable = [r for r in rows if r["answerable"] == "1"]
    details, summary = [], {}
    for mode in MODES:
        h1 = h5 = 0
        for r in answerable:
            hits = search(r["question"], equipment_type=EQUIPMENT, k=5, mode=mode)
            ranks = [i + 1 for i, h in enumerate(hits) if is_hit(h, r)]
            h1 += bool(ranks) and ranks[0] == 1
            h5 += bool(ranks)
            details.append({
                "mode": mode,
                "question": r["question"],
                "expected": r["expected_doc_id"],
                "hit_rank": ranks[0] if ranks else "MISS",
                "top_result": f"{hits[0]['doc_id']} | {hits[0]['section']}" if hits else "",
            })
        summary[mode] = (h1 / len(answerable), h5 / len(answerable))

    with open(EVALS / "results_retrieval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0]))
        w.writeheader()
        w.writerows(details)

    print(f"\nRetrieval ({len(answerable)} answerable questions)")
    print("| Mode | Hit@1 | Hit@5 |\n| --- | --- | --- |")
    for mode, (a, b) in summary.items():
        print(f"| {mode} | {a:.2f} | {b:.2f} |")
    print("Per-question results saved to evals/results_retrieval.csv")


def answer(question):
    hits = search(question, equipment_type=EQUIPMENT)
    passages = format_passages(hits)
    resp = client.chat.completions.create(
        model=LLM_MODEL, temperature=0,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"{passages}\n\nQuestion: {question}"}])
    return resp.choices[0].message.content, passages


def faithfulness(answer_text, passages):
    resp = client.chat.completions.create(
        model=LLM_MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": JUDGE},
                  {"role": "user", "content": f"PASSAGES:\n{passages}\n\nANSWER:\n{answer_text}"}])
    claims = json.loads(resp.choices[0].message.content).get("claims", [])
    if not claims:
        return 1.0, claims
    return sum(bool(c.get("supported")) for c in claims) / len(claims), claims


def generation_eval(rows):
    details, faith, refusals = [], [], []
    for r in rows:
        text, passages = answer(r["question"])
        refused = "not found in the manuals" in text.lower()
        row = {"question": r["question"], "answerable": r["answerable"], "refused": refused,
               "faithfulness": "", "answer": text}
        if r["answerable"] == "1":
            score, claims = faithfulness(text, passages)
            faith.append(score)
            row["faithfulness"] = round(score, 2)
            row["unsupported_claims"] = "; ".join(c["claim"] for c in claims if not c.get("supported"))
        else:
            refusals.append(refused)
        details.append(row)

    fields = ["question", "answerable", "refused", "faithfulness", "unsupported_claims", "answer"]
    with open(EVALS / "results_generation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(details)

    print("\nGeneration (hybrid + re-ranker)")
    print(f"Average faithfulness (answerable): {sum(faith) / len(faith):.2f}")
    print(f"Correct refusals (unanswerable):   {sum(refusals)}/{len(refusals)}")
    print("Answers and unsupported claims saved to evals/results_generation.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="retrieval only, no API calls")
    args = parser.parse_args()
    with open(EVALS / "rag_golden.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    retrieval_eval(rows)
    if not args.no_llm:
        generation_eval(rows)
