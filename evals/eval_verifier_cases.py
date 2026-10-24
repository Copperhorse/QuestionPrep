#!/usr/bin/env python3
"""
eval_verifier_cases.py: run the pair verifier on the game-loop test cases in scoring_cases.py.

    uv run python evals/eval_verifier_cases.py                   # source = the whole reference answer
    uv run python evals/eval_verifier_cases.py --quote sentence  # source quote = best-matching sentence

Each case is a reference answer (REFERENCES[domain], a paragraph) plus a user answer of a known kind, written to
test the interview scorer. Here the reference plays the source chunk, the question is the one eval_game_loop.py
uses ("Explain <domain>."), and the user answer is the answer being checked. Both checks are run unchanged: the old
lexical -> bge -> NLI validator ("old") and qp_pipeline.verify ("new").

Expected verdicts for "is this answer supported by the source and does it answer the question":
  accept: paraphrase, terminology (different words, same content), verbatim
  reject: contradiction, unrelated, hallucinated, critical_error
  not scored: detailed (adds true facts that are not in the source), vague (thin), cutoff (incomplete)
"""

import argparse
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from build_gold_set import best_quote  # noqa: E402
from eval_verifier import legacy_verifier  # noqa: E402
from qp_pipeline import verify  # noqa: E402
from scoring_cases import REFERENCES, TEST_CASES  # noqa: E402

OUT = Path(__file__).parent / "results" / "verifier_cases.json"
ACCEPT = {"paraphrase", "terminology", "verbatim"}
REJECT = {"contradiction", "unrelated", "hallucinated", "critical_error"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quote", choices=["reference", "sentence"], default="reference")
    args = ap.parse_args()
    logging.disable(logging.INFO)

    old, new = legacy_verifier(), verify.default_verifier()
    rows = []
    print(f"{'#':<3}{'domain':<21}{'kind':<14}{'old':<5}{'new':<5} new reason (old reason if different in kind)")
    for case in TEST_CASES:
        chunk = REFERENCES[case["domain"]]
        pair = {
            "question": f"Explain {case['domain']}.",
            "answer": case["user_answer"],
            "quote": chunk
            if args.quote == "reference"
            else best_quote(f"Explain {case['domain']}.", case["user_answer"], chunk),
        }
        o_ok, o_reason = old(pair, chunk)
        n_ok, n_reason = new(pair, chunk)
        rows.append(
            {
                "name": case["name"],
                "domain": case["domain"],
                "kind": case["kind"],
                "old_ok": bool(o_ok),
                "old_reason": o_reason,
                "new_ok": bool(n_ok),
                "new_reason": n_reason,
            }
        )
        num = case["name"].split(".")[0]
        print(
            f"{num:<3}{case['domain'][:20]:<21}{case['kind']:<14}{'yes' if o_ok else 'no':<5}{'yes' if n_ok else 'no':<5}"
            f"{(n_reason or 'accepted')[:70]}"
        )

    by_kind = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        k = by_kind[r["kind"]]
        k[0] += 1
        k[1] += r["old_ok"]
        k[2] += r["new_ok"]
    print(f"\n{'kind':<15}{'expected':<10}{'n':>3}{'old accepts':>13}{'new accepts':>13}")
    for kind, (n, o, w) in sorted(by_kind.items(), key=lambda kv: (kv[0] not in ACCEPT, kv[0] not in REJECT, kv[0])):
        expected = "accept" if kind in ACCEPT else "reject" if kind in REJECT else "-"
        print(f"{kind:<15}{expected:<10}{n:>3}{o:>13}{w:>13}")

    good = [r for r in rows if r["kind"] in ACCEPT]
    bad = [r for r in rows if r["kind"] in REJECT]
    for name, key in (("old", "old_ok"), ("new", "new_ok")):
        print(
            f"{name}: accepts {sum(r[key] for r in good)}/{len(good)} of the answers that should pass, "
            f"and {sum(r[key] for r in bad)}/{len(bad)} of the ones that should fail"
        )
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"quote": args.quote, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
