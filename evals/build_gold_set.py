#!/usr/bin/env python3
"""
build_gold_set.py: turn the enrichment eval runs into a labelled gold set of question/answer pairs,
used by eval_verifier.py to measure how well a verifier separates grounded pairs from bad ones.

    uv run python evals/build_gold_set.py dump  --out candidates.json
    uv run python evals/build_gold_set.py merge --candidates candidates.json --labels labels.json

`dump` reads the scratch databases in results/enrichment/ (git-ignored) and collects every distinct
(chunk, question, answer) that any run accepted or rejected. Rejections do not store their source
quote, so for those the quote is the chunk sentence(s) that best overlap the answer (the same fallback
EnrichmentManager uses when an answer and its quote disagree); `quote_source` records which case it is. Pass-2 refusals are left out.

`labels.json` maps a pair id to {"label": "good" | "bad" | "borderline", "kind": ..., "note": ...}.
`kind` is set for bad pairs: unsupported | not_an_answer | restates_question | partial.
`merge` writes corpus/gold_qa.json (committed), which holds the chunk text so it is self-contained.
"""

import argparse
import hashlib
import json
import random
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results" / "enrichment"
GOLD = HERE / "corpus" / "gold_qa.json"


def _words(text: str):
    """Content words plus numbers and short symbols (so "N = 6" and "d_k" still count)."""
    return {w.lower() for w in re.findall(r"[a-zA-Z]{4,}|\d+", text)}


def best_quote(question: str, answer: str, chunk: str) -> str:
    """The chunk sentence sharing the most content words with the question and the answer."""
    q, a = _words(question), _words(answer)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk) if len(s.strip()) >= 25]
    scored = sorted(
        ((len(a & _words(s)) / max(1, len(a)) + 0.5 * len(q & _words(s)) / max(1, len(q)), s) for s in sentences),
        reverse=True,
    )
    return scored[0][1] if scored else chunk[:200]


def pair_id(chunk_index: int, question: str, answer: str) -> str:
    key = f"{chunk_index}|{question.strip().lower()}|{answer.strip().lower()}"
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def dump(out: Path) -> list:
    base = sqlite3.connect(str(RESULTS / "base.db"))
    chunks = {i: c for i, c in base.execute("SELECT chunk_index, content FROM chunks")}
    pairs: dict = {}
    for db in sorted(RESULTS.glob("s[0-9]*__*.db")):
        run = db.stem
        con = sqlite3.connect(str(db))
        con.row_factory = sqlite3.Row
        for r in con.execute(
            "SELECT c.chunk_index ci, q.question_text qt, q.answer_text a, q.source_quote sq, q.difficulty d "
            "FROM chunk_questions q JOIN chunks c ON c.chunk_id = q.chunk_id"
        ):
            p = pairs.setdefault(
                pair_id(r["ci"], r["qt"], r["a"]),
                {
                    "chunk_index": r["ci"],
                    "difficulty": r["d"],
                    "question": r["qt"].strip(),
                    "answer": r["a"].strip(),
                    "quote": (r["sq"] or "").strip(),
                    "quote_source": "stored",
                    "outcomes": [],
                },
            )
            p["outcomes"].append({"run": run, "status": "accepted", "reason": ""})
        for r in con.execute(
            "SELECT c.chunk_index ci, q.question_text qt, q.answer_text a, q.level d, q.reason "
            "FROM chunk_rejections q JOIN chunks c ON c.chunk_id = q.chunk_id "
            "WHERE q.question_text != '' AND q.answer_text != ''"
        ):
            p = pairs.setdefault(
                pair_id(r["ci"], r["qt"], r["a"]),
                {
                    "chunk_index": r["ci"],
                    "difficulty": r["d"],
                    "question": r["qt"].strip(),
                    "answer": r["a"].strip(),
                    "quote": "",
                    "quote_source": "fallback",
                    "outcomes": [],
                },
            )
            p["outcomes"].append({"run": run, "status": "rejected", "reason": r["reason"]})
    rows = []
    for pid, p in pairs.items():
        if "NOT ENOUGH INFORMATION" in p["answer"].replace("_", " ").upper():
            continue  # a refusal is not a pair; the pipeline already rejects it in its own step
        if not p["quote"]:
            p["quote"], p["quote_source"] = best_quote(p["question"], p["answer"], chunks[p["chunk_index"]]), "fallback"
        rows.append({"id": pid, **p})
    rows.sort(key=lambda p: (p["chunk_index"], p["question"].lower(), p["id"]))
    out.write_text(
        json.dumps(
            {
                "chunks": {str(k): v for k, v in chunks.items() if any(r["chunk_index"] == k for r in rows)},
                "pairs": rows,
            },
            indent=1,
            ensure_ascii=False,
        )
    )
    return rows


# ------------------------------------------------------------------------- synthetic negatives
# Real bad pairs are rare (the models mostly copy from the chunk), so the gold set also holds
# pairs made bad on purpose from good ones. They test the failure that matters most, a hallucinated
# answer, with known labels. Deterministic (seeded); every one carries synthetic=true.

_NUMBER_WORDS = {"two": "four", "three": "five", "six": "eight", "third": "fifth"}
_INVENTED = [
    "This design was first introduced in 2014 and cuts training cost by about 40%.",
    "The authors report that this step is the main source of the model's accuracy gains.",
    "In practice this is implemented with a lookup table stored on the CPU.",
    "It is applied only during inference and is skipped during training.",
]


def _swap_number(answer: str):
    m = re.search(r"\b(\d+)\b", answer)
    if m:
        n = int(m.group(1))
        return answer[: m.start()] + str(n * 2 if n < 100 else n // 2) + answer[
            m.end() :
        ], "a number in the answer was changed"
    for word, other in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", answer):
            return re.sub(rf"\b{word}\b", other, answer, count=1), f"'{word}' was changed to '{other}'"
    return None


def _swap_terms(answer: str):
    if re.search(r"sine and cosine", answer, re.I):
        return re.sub(
            r"sine and cosine", "ReLU and tanh", answer, count=1, flags=re.I
        ), "sine/cosine replaced by ReLU/tanh"
    return None


def _restated(question: str) -> str:
    q = re.sub(
        r"^(what|which|how|why|where|when)\s+(is|are|does|do|did|was|were)?\s*",
        "",
        question.strip().rstrip("?"),
        flags=re.I,
    )
    return q[:1].upper() + q[1:] + "."


def synthesize(pairs: list, per_kind: int = 22, seed: int = 7) -> list:
    rnd = random.Random(seed)
    good = [p for p in pairs if p["label"] == "good" and len(p["answer"]) < 260 and "NOT_ENOUGH" not in p["answer"]]
    out, used = [], set()

    def add(base, answer, kind, note):
        key = (base["chunk_index"], base["question"].lower(), answer.lower())
        if key in used or answer.strip() == base["answer"].strip():
            return False
        used.add(key)
        out.append(
            {
                **{k: base[k] for k in ("chunk_index", "difficulty", "question", "quote", "quote_source")},
                "id": pair_id(base["chunk_index"], base["question"], answer),
                "answer": answer,
                "outcomes": [],
                "label": "bad",
                "kind": kind,
                "note": f"synthetic: {note}",
                "synthetic": True,
            }
        )
        return True

    def take(fn, kind):
        n, order = 0, good[:]
        rnd.shuffle(order)
        for base in order:
            got = fn(base)
            if got and add(base, got[0], kind, got[1]):
                n += 1
            if n >= per_kind:
                break

    take(lambda b: _swap_number(b["answer"]), "unsupported")
    take(lambda b: _swap_terms(b["answer"]), "unsupported")
    take(
        lambda b: (b["answer"].rstrip() + " " + rnd.choice(_INVENTED), "an unsupported sentence was appended"),
        "unsupported",
    )
    by_chunk = {}
    for b in good:
        by_chunk.setdefault(b["chunk_index"], []).append(b)
    take(
        lambda b: (
            rnd.choice(by_chunk[rnd.choice([c for c in by_chunk if c != b["chunk_index"]])])["answer"],
            "answer taken from a different chunk",
        ),
        "not_an_answer",
    )
    take(lambda b: (_restated(b["question"]), "the answer is the question reworded"), "restates_question")
    return out


def merge(candidates: Path, labels: Path) -> dict:
    data = json.loads(candidates.read_text())
    lab = json.loads(labels.read_text())
    missing = [p["id"] for p in data["pairs"] if p["id"] not in lab]
    if missing:
        sys.exit(f"{len(missing)} pairs have no label, e.g. {missing[:5]}")
    unknown = sorted(set(lab) - {p["id"] for p in data["pairs"]})
    if unknown:
        sys.exit(f"labels for unknown ids: {unknown[:5]}")
    for p in data["pairs"]:
        label = lab[p["id"]]
        assert label["label"] in ("good", "bad", "borderline"), (p["id"], label)
        assert (label["label"] == "bad") == bool(label.get("kind")), f"kind must be set for bad pairs only: {p['id']}"
        p.update(label=label["label"], kind=label.get("kind", ""), note=label.get("note", ""))
    data["pairs"] += synthesize(data["pairs"])
    data["about"] = (
        "Question/answer pairs collected from the enrichment eval runs on attention_is_all_you_need.pdf, "
        "labelled by reading each pair against its chunk. Labelled by one reviewer (Claude), so spot-check it. "
        "'quote_source: fallback' means the quote is the chunk sentence best matching the answer, not the model's own quote. "
        "Pairs with synthetic=true were made bad on purpose from good ones (changed number, invented sentence, "
        "answer from another chunk, reworded question)."
    )
    GOLD.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--candidates", type=Path, required=True)
    m.add_argument("--labels", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "dump":
        print(f"{len(dump(args.out))} pairs -> {args.out}")
    else:
        data = merge(args.candidates, args.labels)
        from collections import Counter

        real = [p for p in data["pairs"] if not p.get("synthetic")]
        print("real:", Counter(p["label"] for p in real), Counter(p["kind"] for p in real if p["kind"]))
        print("synthetic:", Counter(p["kind"] for p in data["pairs"] if p.get("synthetic")))
        print(f"-> {GOLD}")


if __name__ == "__main__":
    main()
