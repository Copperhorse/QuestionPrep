#!/usr/bin/env python3
"""
eval_verifier.py: score question/answer verifiers against the labelled gold set (corpus/gold_qa.json).

    uv run python evals/eval_verifier.py                  # every verifier
    uv run python evals/eval_verifier.py --only legacy -v # list the mistakes too

A verifier is a function (pair, chunk_text) -> (accepted, reason). Two rates matter:
  false-accept  bad pairs that got through (hallucination risk; lower is safer)
  false-reject  good pairs that were thrown away (lost yield)
`borderline` pairs are ignored. Real bad pairs are few, so the synthetic ones (made bad on purpose,
see build_gold_set.py) are reported separately per kind.

Needs the bge / NLI weights (no llama server, no network).
"""

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

GOLD = Path(__file__).parent / "corpus" / "gold_qa.json"
os.environ.setdefault("TQDM_DISABLE", "1")  # sentence-transformers prints a progress bar per encode()


def load_gold():
    data = json.loads(GOLD.read_text())
    return data["pairs"], {int(k): v for k, v in data["chunks"].items()}


# ------------------------------------------------------------------------------ verifiers


def legacy_verifier():
    """The checks EnrichmentManager applied before verify.py: quote guard, answer/quote overlap,
    deflection filter and AnswerValidator (lexical, bge, NLI, why/how rule)."""
    from qp_pipeline.Enricher import DEFLECTION_PATTERN, AnswerValidator, _content_words, _quote_is_grounded

    validator = AnswerValidator()

    def check(pair, chunk):
        quote = pair["quote"]
        ok, reason = _quote_is_grounded(quote, chunk)
        if not ok:
            return False, f"Weak quote: {reason}"
        answer_words, quote_words = _content_words(pair["answer"]), _content_words(quote)
        if answer_words and quote_words and len(answer_words & quote_words) / len(answer_words) < 0.12:
            best, best_overlap = "", 0.0
            for sent in (s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk) if len(s.strip()) >= 25):
                words = _content_words(sent)
                overlap = len(answer_words & words) / len(answer_words) if words else 0.0
                if overlap > best_overlap:
                    best, best_overlap = sent, overlap
            if best_overlap >= 0.20 and best:
                quote = best
            else:
                return False, "Quote/answer mismatch"
        if DEFLECTION_PATTERN.search(pair["answer"]):
            return False, "Deflection"
        return validator.validate(pair["question"], pair["answer"], chunk, quote)

    return check


def _new_verifier():
    from qp_pipeline import verify  # added in the next step; absent until then

    return verify.default_verifier()


VERIFIERS = {"legacy": legacy_verifier, "new": _new_verifier}


# ------------------------------------------------------------------------------ scoring


def score(name, check, pairs, chunks, verbose=False):
    rows = []
    for p in pairs:
        if p["label"] == "borderline":
            continue
        ok, reason = check(p, chunks[p["chunk_index"]])
        rows.append((p, ok, reason))
    good = [r for r in rows if r[0]["label"] == "good"]
    real_bad = [r for r in rows if r[0]["label"] == "bad" and not r[0].get("synthetic")]
    syn_bad = [r for r in rows if r[0]["label"] == "bad" and r[0].get("synthetic")]

    def pct(n, d):
        return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"

    fa_real = [r for r in real_bad if r[1]]
    fa_syn = [r for r in syn_bad if r[1]]
    fr = [r for r in good if not r[1]]
    print(f"\n=== {name}")
    print(f"  false-reject  (good pairs discarded)     {pct(len(fr), len(good))}")
    print(f"  false-accept  (real bad pairs accepted)  {pct(len(fa_real), len(real_bad))}")
    print(f"  false-accept  (synthetic bad accepted)   {pct(len(fa_syn), len(syn_bad))}")
    by_kind = defaultdict(lambda: [0, 0])
    for p, ok, _ in real_bad + syn_bad:
        by_kind[p["kind"]][1] += 1
        by_kind[p["kind"]][0] += ok
    print("  bad accepted by kind:", {k: f"{a}/{t}" for k, (a, t) in sorted(by_kind.items())})
    print("  good rejected by reason:", dict(Counter(re.sub(r"[\d.()%]+", "#", r[2])[:38] for r in fr).most_common(6)))
    if verbose:
        for p, ok, reason in fa_real:
            print(f"    ACCEPTED BAD [{p['kind']}] {p['question'][:70]} -> {p['answer'][:70]}")
        for p, ok, reason in fa_syn:
            print(f"    ACCEPTED SYN [{p['kind']}] {p['question'][:60]} -> {p['answer'][:80]}")
        for p, ok, reason in fr[:25]:
            print(f"    REJECTED GOOD ({reason[:40]}) {p['question'][:70]} -> {p['answer'][:60]}")
    return {"false_reject": len(fr), "good": len(good), "fa_real": len(fa_real), "real_bad": len(real_bad),
            "fa_syn": len(fa_syn), "syn_bad": len(syn_bad)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(VERIFIERS), help="score one verifier")
    ap.add_argument("-v", "--verbose", action="store_true", help="list the mistakes")
    args = ap.parse_args()
    logging.disable(logging.INFO)
    pairs, chunks = load_gold()
    n = Counter(("synthetic " if p.get("synthetic") else "") + p["label"] for p in pairs)
    print(f"gold set: {dict(n)}")
    for name in [args.only] if args.only else VERIFIERS:
        try:
            check = VERIFIERS[name]()
        except ImportError as e:
            print(f"\n=== {name}: not available ({e})")
            continue
        score(name, check, pairs, chunks, args.verbose)


if __name__ == "__main__":
    sys.exit(main())
