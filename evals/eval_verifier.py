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
    return {
        "false_reject": len(fr),
        "good": len(good),
        "fa_real": len(fa_real),
        "real_bad": len(real_bad),
        "fa_syn": len(fa_syn),
        "syn_bad": len(syn_bad),
    }


_JUDGE_SYSTEM = "You are a strict grader of question-answer pairs. You compare an answer with a source quote. Output ONLY valid JSON."
_JUDGE_USER = """### SOURCE QUOTE
{quote}

### QUESTION
{question}

### ANSWER
{answer}

### TASK
Grade the ANSWER. Work in this order:
1. "asked_for": in 3 to 8 words, what kind of thing does the QUESTION ask for (a number, a name, a reason,
   a purpose, a method, a difference, ...)?
2. "answer_gives": in 3 to 8 words, what kind of thing does the ANSWER actually give?
3. "answers_question": true only if "answer_gives" is the same kind of thing as "asked_for" AND the ANSWER
   is more than a repetition of the QUESTION's own words.
4. "unsupported": list every claim in the ANSWER that the SOURCE QUOTE does not state (empty list if none).
5. "supported": true only if "unsupported" is empty.

### OUTPUT (JSON only)
{{"asked_for": "...", "answer_gives": "...", "answers_question": true, "unsupported": [], "supported": true}}
"""


def _judge(client, question, answer, quote):
    """{"answers_question": bool, "supported": bool} from the served model, or None without a verdict.
    The booleans are read from the text: small models add stray braces that JSON repair misreads."""
    import re

    text = client._chat(_JUDGE_SYSTEM, _JUDGE_USER.format(quote=quote, question=question, answer=answer), 220)
    out = {}
    for key in ("answers_question", "supported"):
        m = re.search(rf'"{key}"\s*:\s*(true|false)', text, re.IGNORECASE)
        if not m:
            return None
        out[key] = m.group(1).lower() == "true"
    return out


def score_judge(model_key, pairs, chunks, n_good, n_syn, seed=11):
    """Run an LLM as judge with a served model on a sample of the gold set (an experiment, not a pipeline
    feature: the pipeline no longer has a judge because none of these helped, see evals/report.md).

    Prints how the judge alone treats good / real-bad / synthetic-bad pairs, and the combined
    result with the deterministic verifier (a pair must pass both). Costs one LLM call per pair.
    """
    import random
    import time

    from eval_enrichment import PORT, RESULTS, LlamaServer
    from qp_pipeline import verify
    from qp_pipeline.Enricher import LLMClient
    from qp_pipeline.prompts import get_prompt_set

    rnd = random.Random(seed)
    good = [p for p in pairs if p["label"] == "good"]
    real_bad = [p for p in pairs if p["label"] == "bad" and not p.get("synthetic")]
    syn = [p for p in pairs if p.get("synthetic")]
    sample = real_bad + rnd.sample(good, min(n_good, len(good))) + rnd.sample(syn, min(n_syn, len(syn)))
    det = verify.default_verifier()
    rows = []
    started = time.time()
    with LlamaServer(model_key, 0, RESULTS / f"judge__{model_key}.llama.log"):
        client = LLMClient(f"http://127.0.0.1:{PORT}/v1", timeout=240, prompts=get_prompt_set())
        for i, p in enumerate(sample, 1):
            quote = verify.locate_quote(p["quote"], chunks[p["chunk_index"]]) or p["quote"]
            verdict = _judge(client, p["question"], p["answer"], quote)
            det_ok, _ = det(p, chunks[p["chunk_index"]])
            rows.append((p, verdict, det_ok))
            if i % 20 == 0:
                print(f"  judged {i}/{len(sample)}", flush=True)
    secs = time.time() - started
    calls = len(rows)
    saved = RESULTS.parent / "judges" / f"llm__{model_key}.json"
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text(
        json.dumps(
            {
                "model": model_key,
                "seconds": round(secs, 1),
                "pairs": {
                    p["id"]: {
                        "label": p["label"],
                        "kind": p.get("kind", ""),
                        "synthetic": bool(p.get("synthetic")),
                        "question": p["question"],
                        "answer": p["answer"],
                        "verdict": v,
                        "deterministic_ok": det_ok,
                    }
                    for p, v, det_ok in rows
                },
            },
            indent=1,
        )
    )

    def passes(v):  # an unparsable reply leaves the pair as the deterministic checks judged it
        return True if v is None else (v["answers_question"] and v["supported"])

    def rate(sel, f):
        sel = list(sel)
        return f"{sum(f(r) for r in sel)}/{len(sel)}"

    groups = {
        "good": lambda r: r[0]["label"] == "good",
        "real bad": lambda r: r[0]["label"] == "bad" and not r[0].get("synthetic"),
        "synthetic bad": lambda r: r[0].get("synthetic"),
    }
    print(
        f"\n=== judge: {model_key}  ({calls} calls, {secs / calls:.1f} s each, {sum(r[1] is None for r in rows)} unparsable)"
    )
    print(f"  {'':16}{'judge accepts':>15}{'det accepts':>13}{'both accept':>13}")
    for name, sel in groups.items():
        rs = [r for r in rows if sel(r)]
        print(
            f"  {name:16}{rate(rs, lambda r: passes(r[1])):>15}{rate(rs, lambda r: r[2]):>13}{rate(rs, lambda r: passes(r[1]) and r[2]):>13}"
        )
    print("  by verdict field (accepts):")
    for field in ("answers_question", "supported"):
        cells = []
        for name, sel in groups.items():
            rs = [r for r in rows if sel(r) and r[1] is not None]
            cells.append(f"{name} {sum(r[1][field] for r in rs)}/{len(rs)}")
        print(f"    {field:17}" + "   ".join(cells))
    for p, v, det_ok in rows:
        if p["label"] == "bad" and not p.get("synthetic") and passes(v) and det_ok:
            print(f"    STILL ACCEPTED [{p['kind']}] {p['question'][:70]} -> {p['answer'][:60]}")
    for p, v, det_ok in rows:
        if p["label"] == "good" and det_ok and not passes(v):
            print(f"    JUDGE REJECTED GOOD {v} {p['question'][:60]} -> {p['answer'][:50]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(VERIFIERS), help="score one verifier")
    ap.add_argument("-v", "--verbose", action="store_true", help="list the mistakes")
    ap.add_argument(
        "--judge", metavar="MODEL", help="also run the LLM judge with this served model (see eval_enrichment.MODELS)"
    )
    ap.add_argument("--sample-good", type=int, default=60)
    ap.add_argument("--sample-syn", type=int, default=30)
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
    if args.judge:
        score_judge(args.judge, pairs, chunks, args.sample_good, args.sample_syn)


if __name__ == "__main__":
    sys.exit(main())
