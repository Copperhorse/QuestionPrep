#!/usr/bin/env python3
"""
eval_game_loop.py: score the labelled cases in scoring_cases.py with the REAL LogicEngine
(real bge + NLI models, no llama server needed) and print / save a report.

Run:  uv run python evals/eval_game_loop.py            # writes evals/results/game_loop.json
      QP_DEVICE=cpu uv run python evals/eval_game_loop.py

This replaces the old test_game_loop.py, which scored against a private copy of the engine
(FixedLogicEngine) and so could not catch regressions in game_loop.py.
The pass/fail version of the same cases is tests/test_scoring_real_models.py (pytest -m gpu).
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from qp_pipeline.game_loop import LogicEngine, QuestionObj  # noqa: E402
from scoring_cases import REFERENCES, TEST_CASES  # noqa: E402

OUT = Path(__file__).parent / "results" / "game_loop.json"


def load_engine() -> LogicEngine:
    # analyze_response needs no DB, so skip the constructor.
    engine = LogicEngine.__new__(LogicEngine)
    if LogicEngine._get_bi_encoder() is None:
        sys.exit("bi-encoder could not be loaded (needs sentence-transformers and the bge model)")
    LogicEngine._get_ce_model()
    return engine


def score_case(engine: LogicEngine, case: dict):
    q = QuestionObj(
        id=f"case_{case['name'].split('.')[0]}",
        text=f"Explain {case['domain']}.",
        answer=REFERENCES[case["domain"]],
        type="open",
        difficulty="Medium",
        tags=[],
    )
    return engine.analyze_response(q, case["user_answer"])


def main() -> None:
    engine = load_engine()
    rows = []
    print(f"{'Case':<48} {'Final':>6} {'Bi':>6} {'Lex':>6} {'Ratio':>6}  {'NLI':<5} Grader")
    print("-" * 110)
    for case in TEST_CASES:
        r = score_case(engine, case)
        nli = r.nli.verdict[:5] if r.nli else "-"
        print(
            f"{case['name']:<48} {r.similarity:6.2f} {r.bi_score:6.2f} {r.lexical_score:6.2f} {r.length_ratio:6.2f}  {nli:<5} {r.grader}"
        )
        rows.append(
            {
                "case": case["name"],
                "domain": case["domain"],
                "kind": case["kind"],
                "band": case["band"],
                "expected": case["expected"],
                "similarity": round(r.similarity, 4),
                "bi_score": round(r.bi_score, 4),
                "lexical_score": round(r.lexical_score, 4),
                "length_ratio": round(r.length_ratio, 4),
                "grader": r.grader,
                "nli_verdict": r.nli.verdict if r.nli else None,
                "in_band": case["band"][0] <= r.similarity <= case["band"][1],
            }
        )
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    ok = sum(r["in_band"] for r in rows)
    print(f"\n{ok}/{len(rows)} inside their expected band. Saved {OUT}")


if __name__ == "__main__":
    main()
