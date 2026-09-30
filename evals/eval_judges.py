#!/usr/bin/env python3
"""
eval_judges.py: compare small "is this claim supported by this text?" classifiers on the gold set.

    uv run python evals/eval_judges.py score --model hhem
    uv run --with "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@b58b9fa69acbd1015ec970fa65dd752413a053d2" \\
        python evals/eval_judges.py score --model minicheck-roberta-large
    uv run python evals/eval_judges.py report

`score` writes one support score per gold pair to results/judges/<model>__<hypothesis>__<premise>.json (git-ignored);
`report` reads them all and prints, per model, AUROC (good vs bad) and the false-reject / false-accept rates at
the threshold that keeps false-reject on good pairs at or below 3%. Premise = the model's quote snapped to the
chunk; hypothesis = the answer ("answer") or "question answer" ("qa"). No llama server is needed.

These classifiers judge whether the answer is *supported*. They cannot tell whether it answers the question.
Third-party code: HHEM runs the model repo's own code (trust_remote_code), pinned to HHEM_REVISION and read
before use; MiniCheck is a pip package pinned to a commit and only loads standard Hugging Face models.
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
OUT = HERE / "results" / "judges"
os.environ.setdefault("TQDM_DISABLE", "1")

HHEM_REVISION = "8e4a2e6e96c708cc76c2344f7e4757df2515292c"  # vectara/hallucination_evaluation_model, reviewed
MODELS = ["hhem", "minicheck-roberta-large", "minicheck-deberta-v3-large", "minicheck-flan-t5-large", "qa-squad2", "nli-xsmall", "d1"]
MAX_FALSE_REJECT = 0.03


# ------------------------------------------------------------------------------ scoring


def _texts(pairs, chunks, hypothesis, premise="quote"):
    from qp_pipeline import verify

    premises, claims = [], []
    for p in pairs:
        chunk = chunks[p["chunk_index"]]
        premises.append(chunk if premise == "chunk" else verify.locate_quote(p["quote"], chunk) or p["quote"])
        claims.append(p["answer"] if hypothesis == "answer" else f"{p['question']} {p['answer']}")
    return premises, claims


def score_hhem(premises, claims):
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        "vectara/hallucination_evaluation_model", revision=HHEM_REVISION, trust_remote_code=True
    )
    scores = []
    for i in range(0, len(premises), 16):
        scores += [float(s) for s in model.predict(list(zip(premises[i : i + 16], claims[i : i + 16])))]
    return scores


def score_minicheck(name, premises, claims):
    import nltk

    for pkg in ("punkt_tab", "punkt"):
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    from minicheck.minicheck import MiniCheck

    scorer = MiniCheck(model_name=name, cache_dir=str(OUT / "ckpts"))
    _, probs, _, _ = scorer.score(docs=premises, claims=claims)
    return [float(p) for p in probs]


def score_nli(premises, claims):
    """1 - P(contradiction) from the NLI cross-encoder the old validator used (label order:
    contradiction, entailment, neutral). Testing a contradiction-only veto: a low score means the source
    contradicts the answer; "neutral" is deliberately not penalised."""
    import numpy as np
    from qp_core import models

    model = models.get_cross_encoder("cross-encoder/nli-deberta-v3-xsmall")
    scores = []
    for i in range(0, len(premises), 16):
        logits = np.array(model.predict(list(zip(premises[i : i + 16], claims[i : i + 16]))), dtype=np.float64)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        scores += [float(1 - p[0]) for p in e / e.sum(axis=1, keepdims=True)]
    return scores


D1_URL = "https://api.liquid.ai/decisions/v1/systemone"
D1_MIN_THRESHOLD = 0.867  # min(supported, answers_question) cut-off that keeps 97% of the good gold pairs; set on the gold set
D1_QUESTIONS = {  # phrasings fixed before the first run; not tuned on the gold set
    "supported": "Is every claim made in the ANSWER stated in or directly implied by the SOURCE?",
    "answers_question": "Does the ANSWER directly give the specific thing the QUESTION asks for?",
}


def d1_call(client, key, source, question, answer, retries=6):
    """One D1 call (Liquid AI decision model, yes/no questions, no generated tokens) -> {name: P(yes)}."""
    import time

    state = f"SOURCE:\n{source}\n\nQUESTION:\n{question}\n\nANSWER:\n{answer}"
    body = {"model": "d1:free", "state": state,
            "questions": {k: {"type": "noul", "instructions": v} for k, v in D1_QUESTIONS.items()}}
    for attempt in range(retries):
        r = client.post(D1_URL, json=body, headers={"Authorization": f"Bearer {key}"})
        if r.status_code == 200:
            ans = r.json()["answers"]
            return {k: float(ans[k]["noul"]) for k in D1_QUESTIONS}
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"D1 returned {r.status_code}: {r.text[:200]}")
    raise RuntimeError("D1: too many retries")


def score_d1(sources, questions, answers, workers=4):
    """Both D1 questions for every (source, question, answer); the key comes from LIQUID_API_KEY only."""
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    key = os.environ.get("LIQUID_API_KEY")
    if not key:
        sys.exit("set LIQUID_API_KEY (never put it in a file in the repo)")
    with httpx.Client(timeout=60) as client, ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda t: d1_call(client, key, *t), zip(sources, questions, answers)))
    return {k: [r[k] for r in results] for k in D1_QUESTIONS}


def score_qa_span(premises, questions, answers):
    """Does the answer contain what an extractive QA model picks as the answer to the question?

    An extractive reader (deepset/roberta-base-squad2, standard transformers, no remote code) reads the
    premise and the question and returns a span. The score is the share of that span's words that also
    occur in the given answer, so an answer that skips the thing asked for scores low.
    """
    import re

    from transformers import pipeline

    qa = pipeline("question-answering", model="deepset/roberta-base-squad2", revision="main")
    words = lambda t: set(re.findall(r"[a-z0-9]+", t.lower()))
    scores = []
    for premise, question, answer in zip(premises, questions, answers):
        out = qa(question=question, context=premise, handle_impossible_answer=True)
        span = words(out["answer"])
        scores.append(len(span & words(answer)) / len(span) if span else 0.0)
    return scores


def cmd_score(args):
    from eval_verifier import load_gold

    logging.disable(logging.INFO)
    pairs, chunks = load_gold()
    pairs = [p for p in pairs if p["label"] != "borderline"]
    premises, claims = _texts(pairs, chunks, args.hypothesis, args.premise)
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    if args.model == "d1":
        both = score_d1(premises, [p["question"] for p in pairs], [p["answer"] for p in pairs])
        both["min"] = [min(a, b) for a, b in zip(both["supported"], both["answers_question"])]
        secs = time.time() - started
        for name, scores in (("d1-supported", both["supported"]), ("d1-answers", both["answers_question"]), ("d1-min", both["min"])):
            path = OUT / f"{name}__answer__{args.premise}.json"
            path.write_text(json.dumps({"model": name, "hypothesis": "answer", "premise": args.premise, "seconds": round(secs, 1),
                                        "pairs": len(pairs), "scores": {p["id"]: s for p, s in zip(pairs, scores)}}, indent=1))
        print(f"d1 ({args.premise}): {len(pairs)} pairs x 2 questions in {secs:.0f}s ({secs / len(pairs):.2f}s each) -> d1-supported / d1-answers / d1-min")
        return
    if args.model == "qa-squad2":
        scores = score_qa_span(premises, [p["question"] for p in pairs], [p["answer"] for p in pairs])
    elif args.model == "nli-xsmall":
        scores = score_nli(premises, claims)
    elif args.model == "hhem":
        scores = score_hhem(premises, claims)
    else:
        scores = score_minicheck(args.model.removeprefix("minicheck-"), premises, claims)
    secs = time.time() - started
    path = OUT / f"{args.model}__{args.hypothesis}__{args.premise}.json"
    path.write_text(json.dumps({"model": args.model, "hypothesis": args.hypothesis, "premise": args.premise, "seconds": round(secs, 1),
                                "pairs": len(pairs), "scores": {p["id"]: s for p, s in zip(pairs, scores)}}, indent=1))
    print(f"{args.model} ({args.hypothesis}, premise={args.premise}): {len(pairs)} pairs in {secs:.1f}s ({secs / len(pairs):.2f}s each) -> {path}")


# ------------------------------------------------------------------------------ report


def auroc(pos, neg):
    """P(a random positive scores above a random negative); ties count half."""
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def cmd_report(_args):
    from eval_verifier import load_gold
    from qp_pipeline import verify

    logging.disable(logging.INFO)
    pairs, chunks = load_gold()
    pairs = [p for p in pairs if p["label"] != "borderline"]
    det = verify.default_verifier()
    det_ok = {p["id"]: det(p, chunks[p["chunk_index"]])[0] for p in pairs}
    good = [p for p in pairs if p["label"] == "good"]
    real_bad = [p for p in pairs if p["label"] == "bad" and not p.get("synthetic")]
    syn_bad = [p for p in pairs if p.get("synthetic")]
    print(f"gold set (borderline excluded): {len(good)} good, {len(real_bad)} real bad, {len(syn_bad)} synthetic bad")
    print(f"deterministic verifier alone: rejects {sum(not det_ok[p['id']] for p in good)}/{len(good)} good; "
          f"accepts {sum(det_ok[p['id']] for p in real_bad)}/{len(real_bad)} real bad, {sum(det_ok[p['id']] for p in syn_bad)}/{len(syn_bad)} synthetic bad\n")
    files = sorted(f for f in OUT.glob("*__*.json") if not f.name.startswith("llm__"))  # llm__ files hold LLM-judge verdicts
    if not files:
        sys.exit("no score files: run `eval_judges.py score --model ...` first")
    for f in files:
        data = json.loads(f.read_text())
        s = data["scores"]
        gs = sorted(s[p["id"]] for p in good)
        thr = gs[int(MAX_FALSE_REJECT * len(gs))]  # at most 3% of good pairs fall below it
        acc = lambda ps: sum(s[p["id"]] >= thr for p in ps)
        both = lambda ps: sum(s[p["id"]] >= thr and det_ok[p["id"]] for p in ps)
        print(f"=== {data['model']}  hypothesis={data['hypothesis']}  premise={data.get('premise', 'quote')}  ({data['seconds'] / data['pairs']:.2f} s/pair)")
        print(f"  AUROC good vs real bad {auroc([s[p['id']] for p in good], [s[p['id']] for p in real_bad]):.3f}   "
              f"good vs synthetic bad {auroc([s[p['id']] for p in good], [s[p['id']] for p in syn_bad]):.3f}")
        print(f"  threshold {thr:.3f} (keeps {len(gs) - int(MAX_FALSE_REJECT * len(gs))}/{len(gs)} good)")
        print(f"  bad accepted   real {acc(real_bad)}/{len(real_bad)}   synthetic {acc(syn_bad)}/{len(syn_bad)}"
              f"   | with deterministic layers too: real {both(real_bad)}/{len(real_bad)}, synthetic {both(syn_bad)}/{len(syn_bad)}")
        by_kind = defaultdict(lambda: [0, 0, 0])
        for p in real_bad + syn_bad:
            k = by_kind[p["kind"]]
            k[1] += 1
            k[0] += s[p["id"]] >= thr
            k[2] += s[p["id"]] >= thr and det_ok[p["id"]]
        print("  by kind (classifier alone / plus deterministic):",
              {k: f"{a}/{t} , {b}/{t}" for k, (a, t, b) in sorted(by_kind.items())})
        print(f"  good kept by classifier + deterministic: {sum(s[p['id']] >= thr and det_ok[p['id']] for p in good)}/{len(good)}\n")


def cmd_d1_check(_args):
    """Out-of-sample checks for D1 with the threshold fixed on the gold set: the accepted pairs of the `s5` generation
    runs (three of them read as wrong or weak before D1 was run) and the 34 game-loop cases."""
    import sqlite3
    import statistics as st
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from scoring_cases import REFERENCES, TEST_CASES

    key = os.environ.get("LIQUID_API_KEY") or sys.exit("set LIQUID_API_KEY")
    base = sqlite3.connect(str(OUT.parent / "enrichment" / "base.db"))
    chunk = {i: c for i, c in base.execute("SELECT chunk_index, content FROM chunks")}
    weak = {"What modification is made to the self-attention sub-layer in the decoder to prevent positions from attending to subsequent positions?",
            "What are the positional encodings used in this model?", "What are the positional encodings composed of?"}
    items = []
    for model in ("lfm2.5-2.6b", "sharp-minicpm5"):
        con = sqlite3.connect(str(OUT.parent / "enrichment" / f"s5__{model}__fewshot__b0.db"))
        for ci, q, a in con.execute("SELECT c.chunk_index, q.question_text, q.answer_text FROM chunk_questions q JOIN chunks c ON c.chunk_id = q.chunk_id"):
            items.append((model, chunk[ci], q, a, model == "lfm2.5-2.6b" and q in weak))
    cases = [(c, REFERENCES[c["domain"]], f"Explain {c['domain']}.") for c in TEST_CASES]
    with httpx.Client(timeout=60) as client, ThreadPoolExecutor(4) as pool:
        res = list(pool.map(lambda t: d1_call(client, key, t[1], t[2], t[3]), items))
        res2 = list(pool.map(lambda t: d1_call(client, key, t[1], t[2], t[0]["user_answer"]), cases))
    mins = [min(r.values()) for r in res]
    print(f"s5 generation runs: {len(items)} accepted pairs, threshold {D1_MIN_THRESHOLD}")
    for (m, _, q, a, w), r, mn in sorted(zip(items, res, mins), key=lambda x: x[2]):
        if mn < D1_MIN_THRESHOLD or w:
            print(f"  {'wrong/weak' if w else 'fine':10} min {mn:.3f} (supported {r['supported']:.3f}, answers {r['answers_question']:.3f}) {m[:4]}: {q[:55]} -> {a[:40]}")
    fine = [mn for it, mn in zip(items, mins) if not it[4]]
    print(f"  fine pairs kept {sum(m >= D1_MIN_THRESHOLD for m in fine)}/{len(fine)}; "
          f"wrong/weak removed {sum(mn < D1_MIN_THRESHOLD for it, mn in zip(items, mins) if it[4])}/{sum(it[4] for it in items)}")
    print("\n34 game-loop cases (reference paragraph as the source), by kind:")
    by = {}
    for (c, _, _), r in zip(cases, res2):
        by.setdefault(c["kind"], []).append(r)
    for k, v in sorted(by.items()):
        print(f"  {k:15} n={len(v)}  supported {st.mean(x['supported'] for x in v):.2f}  answers {st.mean(x['answers_question'] for x in v):.2f}"
              f"  accepted {sum(min(x.values()) >= D1_MIN_THRESHOLD for x in v)}/{len(v)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--model", choices=MODELS, required=True)
    sc.add_argument("--hypothesis", choices=["answer", "qa"], default="answer")
    sc.add_argument("--premise", choices=["quote", "chunk"], default="chunk",
                    help="text the answer must be supported by: the snapped quote or the whole chunk")
    sub.add_parser("report")
    sub.add_parser("d1-check", help="D1 on the s5 generation pairs and the game-loop cases (needs LIQUID_API_KEY)")
    args = ap.parse_args()
    {"score": cmd_score, "report": cmd_report, "d1-check": cmd_d1_check}[args.cmd](args)


if __name__ == "__main__":
    main()
