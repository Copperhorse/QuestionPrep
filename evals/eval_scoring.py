#!/usr/bin/env python3
"""
eval_scoring.py: calibrate the interview scorer (LogicEngine) against labelled answers to real generated references.

    uv run python evals/eval_scoring.py                  # calibration split only
    uv run python evals/eval_scoring.py --split all      # also the held-out questions (look at these last)
    uv run python evals/eval_scoring.py --cases          # also the 34 long-reference cases of eval_game_loop.py

Runs the REAL scorer (bge + NLI, no llama server) on every answer in scoring_answers.py and reports, per split:
  * how well `similarity` ranks the human grade (Spearman, and P(correct answer scores above a worse one)),
  * mean similarity per grade and per answer kind, and per answer-length bucket,
  * which feedback message each grade receives (for example "longer than the reference" shown to correct answers),
  * a replay of difficulty adaptation (the EMA rule of InterviewSession.evaluate_turn) on scripted sessions.
The scorer is not modified here; calibration changes are judged by re-running this script.
"""

import argparse
import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import scoring_answers  # noqa: E402
from qp_pipeline import game_loop  # noqa: E402
from qp_pipeline.game_loop import LogicEngine, QuestionObj  # noqa: E402

OUT = Path(__file__).parent / "results" / "scoring.json"
BUCKETS = [("short <15w", 0, 14), ("medium 15-39w", 15, 39), ("long 40w+", 40, 10_000)]


def load_engine() -> LogicEngine:
    engine = LogicEngine.__new__(LogicEngine)  # analyze_response needs no DB
    if LogicEngine._get_bi_encoder() is None:
        sys.exit("bi-encoder could not be loaded (needs sentence-transformers and the bge model)")
    LogicEngine._get_ce_model()
    return engine


def feedback_category(text: str) -> str:
    t = text.lower()
    for needle, cat in (
        ("longer than the reference", "too_long"),
        ("cut off", "cut_off"),
        ("contradicts", "contradicts"),
        ("correctly captures", "praise"),
        ("aligns well", "praise"),
        ("reasonable coverage", "praise"),
        ("logically aligned", "aligned_lacks"),
        ("does not align", "weak"),
        ("does not directly address", "weak"),
        ("weak logical alignment", "weak"),
        ("captures some relevant", "weak"),
    ):
        if needle in t:
            return cat
    return "other"


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def p_above(better, worse):
    if not better or not worse:
        return float("nan")
    return sum((x > y) + 0.5 * (x == y) for x in better for y in worse) / (len(better) * len(worse))


def score_all(engine, cases):
    rows = []
    for c in cases:
        q = QuestionObj(
            id=c["id"], text=c["question"], answer=c["reference"], type="open", difficulty=c["difficulty"], tags=[]
        )
        r = engine.analyze_response(q, c["answer"])
        rows.append(
            {
                "id": c["id"],
                "kind": c["kind"],
                "grade": c["grade"],
                "words": c["words"],
                "split": c["split"],
                "reference_words": len(c["reference"].split()),
                "similarity": round(r.similarity, 4),
                "bi": round(r.bi_score, 4),
                "length_ratio": round(r.length_ratio, 3),
                "grader": r.grader,
                "nli": r.nli.verdict if r.nli else None,
                "feedback": feedback_category(r.feedback),
            }
        )
    return rows


def report(rows, title):
    print(f"\n{'=' * 100}\n{title}: {len(rows)} answers, {len({r['id'] for r in rows})} questions\n{'=' * 100}")
    sim = [r["similarity"] for r in rows]
    print(f"Spearman(similarity, grade) = {spearman(sim, [r['grade'] for r in rows]):.3f}")
    by_grade = defaultdict(list)
    for r in rows:
        by_grade[r["grade"]].append(r["similarity"])
    print(
        "P(score of a better answer > score of a worse one):",
        "  ".join(
            f"{hi} vs {lo}: {p_above(by_grade[hi], by_grade[lo]):.2f}"
            for hi, lo in ((3, 0), (3, 1), (3, 2), (2, 1), (2, 0), (1, 0))
        ),
    )
    print("\nmean similarity by grade (min .. max):")
    for g in (3, 2, 1, 0):
        v = by_grade[g]
        print(f"  grade {g}: n={len(v):2d}  mean {st.mean(v):.2f}  ({min(v):.2f} .. {max(v):.2f})")
    print(
        "\nby kind:  "
        + "   ".join(
            f"{k} {st.mean(r['similarity'] for r in rows if r['kind'] == k):.2f}"
            for k in (
                "concise",
                "paraphrase",
                "full",
                "mostly",
                "partial",
                "related",
                "vague",
                "cutoff",
                "wrong",
                "unrelated",
            )
            if any(r["kind"] == k for r in rows)
        )
    )
    print(
        "\ncorrect answers (grade 3) by length bucket:  mean similarity / share with a length-related message or penalty"
    )
    for name, lo, hi in BUCKETS:
        v = [r for r in rows if r["grade"] == 3 and lo <= r["words"] <= hi]
        if v:
            flagged = sum(r["feedback"] in ("too_long", "cut_off") or "len penalty" in r["grader"] for r in v)
            print(
                f"  {name:<14} n={len(v):2d}  mean {st.mean(r['similarity'] for r in v):.2f}  flagged {flagged}/{len(v)}"
            )
    print("\nfeedback message by grade:")
    cats = ["praise", "aligned_lacks", "weak", "too_long", "cut_off", "contradicts", "other"]
    print(f"  {'grade':<7}" + "".join(f"{c:>15}" for c in cats))
    for g in (3, 2, 1, 0):
        c = Counter(r["feedback"] for r in rows if r["grade"] == g)
        print(f"  {g:<7}" + "".join(f"{c.get(k, 0):>15}" for k in cats))
    bad_praise = [r for r in rows if r["grade"] == 0 and r["similarity"] >= 0.6]
    cut_high = [r for r in rows if r["kind"] == "cutoff" and r["similarity"] >= 0.55]
    hurt = [
        r
        for r in rows
        if r["grade"] >= 2 and (r["feedback"] in ("too_long", "cut_off") or "len penalty" in r["grader"])
    ]
    print(
        f"\nproblems: correct/mostly-correct answers given a length message or penalty: {len(hurt)}/{sum(r['grade'] >= 2 for r in rows)}"
        f" | wrong or unrelated answers scoring >= 0.6: {len(bad_praise)}/{sum(r['grade'] == 0 for r in rows)}"
        f" | cut-off answers scoring >= 0.55: {len(cut_high)}/{sum(r['kind'] == 'cutoff' for r in rows)}"
    )
    simulate(rows)


def simulate(rows, trials=300, seed=5):
    """Replay InterviewSession.evaluate_turn's difficulty rule on scripted sessions, drawing each turn's score
    from the measured similarities of answers with the given grade."""
    alpha = getattr(game_loop, "DIFFICULTY_ALPHA", 0.3)
    hard = getattr(game_loop, "DIFFICULTY_HARD_ABOVE", 0.75)
    easy = getattr(game_loop, "DIFFICULTY_EASY_BELOW", 0.35)
    pool = defaultdict(list)
    for r in rows:
        pool[r["grade"]].append(r["similarity"])
    scripts = {
        "8 correct": [3] * 8,
        "8 wrong": [0] * 8,
        "8 weak": [1] * 8,
        "3 correct, 3 wrong, 3 correct": [3, 3, 3, 0, 0, 0, 3, 3, 3],
        "alternating correct/wrong": [3, 0] * 4,
        "4 mostly-correct": [2] * 4,
        "3 wrong then 5 correct": [0, 0, 0, 3, 3, 3, 3, 3],
    }
    rnd = random.Random(seed)
    print(
        f"\ndifficulty replay (alpha={alpha}, Hard>{hard}, Easy<{easy}, start 0.5 Medium); "
        f"label after each turn, most common over {trials} draws, and turns to first reach Hard / Easy:"
    )
    for name, grades in scripts.items():
        traj, first_hard, first_easy = [], [], []
        for _ in range(trials):
            score, labels = 0.5, []
            for grade in grades:
                score = alpha * rnd.choice(pool[grade]) + (1 - alpha) * score
                labels.append("Hard" if score > hard else "Easy" if score < easy else "Medium")
            traj.append(labels)
            first_hard.append(labels.index("Hard") + 1 if "Hard" in labels else None)
            first_easy.append(labels.index("Easy") + 1 if "Easy" in labels else None)
        common = [Counter(t[i] for t in traj).most_common(1)[0][0][0] for i in range(len(grades))]
        fh = [x for x in first_hard if x]
        fe = [x for x in first_easy if x]
        print(
            f"  {name:<32} {''.join(common)}   Hard in {len(fh)}/{trials} runs"
            + (f" (median turn {st.median(fh):.0f})" if fh else "")
            + f", Easy in {len(fe)}/{trials}"
            + (f" (median turn {st.median(fe):.0f})" if fe else "")
        )


def run_game_loop_cases(engine):
    from eval_game_loop import score_case
    from scoring_cases import TEST_CASES

    ok, out = 0, []
    for case in TEST_CASES:
        r = score_case(engine, case)
        inb = case["band"][0] <= r.similarity <= case["band"][1]
        ok += inb
        if not inb:
            out.append(
                f"  out of band: {case['name']} ({case['kind']}, expected {case['band']}): {r.similarity:.2f} [{r.grader}]"
            )
    print(
        f"\n{'=' * 100}\nthe 34 long-reference cases (scoring_cases.py): {ok}/{len(TEST_CASES)} in their expected band"
    )
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["calibration", "held_out", "all"], default="calibration")
    ap.add_argument("--cases", action="store_true", help="also run the 34 cases of eval_game_loop.py")
    ap.add_argument("--json", type=Path, default=OUT, help="where to save the per-answer rows")
    args = ap.parse_args()
    import logging

    logging.disable(logging.INFO)
    engine = load_engine()
    cases = scoring_answers.cases()
    if args.split != "all":
        cases = [c for c in cases if c["split"] == args.split]
    rows = score_all(engine, cases)
    args.json.parent.mkdir(exist_ok=True)
    args.json.write_text(json.dumps(rows, indent=1))
    report(rows, f"split = {args.split}")
    if args.cases:
        run_game_loop_cases(engine)


if __name__ == "__main__":
    main()
