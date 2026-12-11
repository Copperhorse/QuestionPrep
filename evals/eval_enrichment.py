#!/usr/bin/env python3
"""
eval_enrichment.py: compare LLMs, prompt sets and reasoning budgets on the ingestion + enrichment
pipeline, using a real PDF (default: evals/corpus/attention_is_all_you_need.pdf).

For every (model, prompt set, reasoning budget) combination it
  1. copies a pre-ingested scratch database (the app's data/ is never touched),
  2. starts `llama serve` for the model (small context, one slot, to keep VRAM low),
  3. runs the real EnrichmentManager on a fixed subset of chunks,
  4. measures yield, rejection reasons, answer grounding, style problems, speed and peak VRAM,
  5. writes evals/results/enrichment/<run>.json and a readable <run>.md sample of accepted questions.

    uv run python evals/eval_enrichment.py run --models sharp-minicpm5 --prompts baseline,grounded --budgets 1024
    uv run python evals/eval_enrichment.py run ... --cooldown 0   # default is a 300 s GPU rest between runs
    uv run python evals/eval_enrichment.py report                 # aggregate every run into summary.md

Only models up to ~4B parameters are registered (8 GB GPU shared with bge + NLI + Docling).
Needs `llama` on PATH, the GGUF files in ~/models, and the bge / NLI weights.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import statistics as st
import subprocess
import sys
import threading
import time
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).parent / "results" / "enrichment"
BASE_DB = RESULTS / "base.db"
PDF = Path(__file__).parent / "corpus" / "attention_is_all_you_need.pdf"
MODELS_DIR = Path(os.environ.get("QP_EVAL_MODELS_DIR", Path.home() / "models"))
PORT = 8090
COOLDOWN_S = 300  # GPU rest between runs; each run keeps the card at full load for minutes
MAX_MODEL_BYTES = 6 * 1024**3  # refuse anything bigger than a ~8B Q4 model

MODELS = {
    "sharp-minicpm5": "Sharp-MiniCPM5-2B-Q8_K_M.gguf",
    "minicpm5": "MiniCPM5-2B-Q8_0.gguf",
    "lfm2.5-2.6b": "LiquidAI_LFM2.5-2.6B-Q6_K.gguf",
    "nanbeige4.2-3b": "Nanbeige_Nanbeige4.2-3B-Q6_K_L.gguf",
}

# chunk_index values of the paper's base DB (see docs in report.md): body text, one formula
CORE_CHUNKS = [6, 9, 12, 15, 21]
SMOKE_CHUNKS = [9, 12]

META_REF = re.compile(
    r"\b(the|this)\s+(passage|text|chunk|section|excerpt|document|source|author|authors)\b|according to", re.I
)
HEDGE = re.compile(r"\b(likely|possibly|perhaps|may|might|could|probably)\b", re.I)


# Rough Bloom level of a question from its wording alone. No LLM involved, so it is free and
# repeatable, but noisy: use it to compare prompt sets, not to grade single questions.
BLOOM_LEVELS = ("Remember", "Understand", "Apply/Analyze")
_ANALYZE = re.compile(
    r"\b(compare[sd]?|contrast|differ\w*|difference|what would|what happens if|would happen|suppose|"
    r"trade-?offs?|versus|vs\.?|rather than|instead of|unlike)\b|\bif\b.*\b(were|was|had|removed|replaced|used)\b",
    re.I,
)
_QUANTITY = re.compile(r"^\s*how (many|much|long|large|big|often)\b", re.I)
_UNDERSTAND = re.compile(r"^\s*(how|why)\b|\b(explain|describe|purpose|reason for|role of)\b", re.I)


def bloom_stem(question: str) -> str:
    if _ANALYZE.search(question):
        return "Apply/Analyze"
    if _QUANTITY.search(question):
        return "Remember"
    return "Understand" if _UNDERSTAND.search(question) else "Remember"


def bloom_counts(questions) -> dict:
    counts = dict.fromkeys(BLOOM_LEVELS, 0)
    for q in questions:
        counts[bloom_stem(q)] += 1
    return counts


# ----------------------------------------------------------------------------- helpers


def _words(text: str):
    return {w.lower() for w in re.findall(r"[a-zA-Z]{4,}", text)}


def _stems(text: str):
    return {w[:5] for w in _words(text)}


def gpu_used_mib() -> int:
    try:
        out = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            .stdout.strip()
            .splitlines()[0]
        )
        return int(out)
    except Exception:
        return 0


class VramSampler:
    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, gpu_used_mib())
            self._stop.wait(1.0)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)


class LlamaServer:
    """`llama serve` for one model. Small context and a single slot keep the KV cache small."""

    def __init__(self, model_key: str, budget: int, log_path: Path, ctx: int = 8192):
        path = MODELS_DIR / MODELS[model_key]
        if not path.exists():
            raise FileNotFoundError(path)
        if path.stat().st_size > MAX_MODEL_BYTES:
            raise ValueError(f"{path.name} is larger than the allowed size for an 8 GB GPU")
        self.cmd = [
            "llama",
            "serve",
            "-m",
            str(path),
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "-ngl",
            "99",
            "-c",
            str(ctx),
            "-np",
            "1",
            "--reasoning-budget",
            str(budget),
        ]
        self.log_path = log_path
        self.proc = None

    def __enter__(self):
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=self.log, start_new_session=True)
        import httpx

        deadline = time.time() + 240
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama serve exited early, see {self.log_path}")
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/v1/models", timeout=2).status_code == 200:
                    return self
            except Exception:
                pass
            time.sleep(2)
        raise TimeoutError("llama serve did not become healthy")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.log.close()
        time.sleep(2)  # let the driver release VRAM


# ------------------------------------------------------------------------------ base DB


def ensure_base_db():
    """Ingest the PDF once with the real pipeline (also serves as the ingestion test)."""
    if BASE_DB.exists():
        return json.loads((RESULTS / "ingestion.json").read_text())
    from qp_core import models
    from qp_core.DBManager import DBManager
    from qp_core.IDGenerator import IDGenerator
    from qp_core.SimHashHandler import SimHashHandler
    from qp_pipeline.ChunkEvaluator import ChunkEvaluator
    from qp_pipeline.ingester import ingest
    from qp_pipeline.MarkdownChunker import ChunkConfig, MarkdownChunker

    RESULTS.mkdir(parents=True, exist_ok=True)
    db = DBManager(str(BASE_DB))
    started = time.time()
    result = ingest(
        PDF,
        db,
        models.get_docling_converter(),
        MarkdownChunker(ChunkConfig(max_chunk_tokens=1000)),
        ChunkEvaluator(),
        IDGenerator(),
        SimHashHandler(),
        on_duplicate="skip",
        sha256=hashlib.sha256(PDF.read_bytes()).hexdigest(),
    )
    info = {"status": result.status, "file_id": result.file_id, "seconds": round(time.time() - started, 1)}
    with db._connection() as con:
        rows = con.execute(
            "SELECT content_type, should_use, COUNT(*) n, ROUND(AVG(estimated_tokens)) tok FROM chunks GROUP BY 1, 2"
        ).fetchall()
    info["chunks"] = [dict(r) for r in rows]
    (RESULTS / "ingestion.json").write_text(json.dumps(info, indent=2))
    return info


# ------------------------------------------------------------------------------ one run


def run_one(
    model: str, prompt_set: str, budget: int, chunks, tag: str, validator, timeout_s: int = 3600, verifier: str = "new"
):
    from qp_core.DBManager import DBManager
    from qp_pipeline import Enricher
    from qp_pipeline.prompts import get_prompt_set

    run_id = f"{tag}__{model}__{prompt_set}__b{budget}"
    scratch = RESULTS / f"{run_id}.db"
    shutil.copy(BASE_DB, scratch)
    db = DBManager(str(scratch))
    with db._connection() as con:
        con.execute("UPDATE chunks SET should_use = 0")
        con.execute(f"UPDATE chunks SET should_use = 1 WHERE chunk_index IN ({','.join('?' * len(chunks))})", chunks)
        file_id = con.execute("SELECT file_id FROM files").fetchone()["file_id"]
        chunk_texts = {r["chunk_id"]: r["content"] for r in con.execute("SELECT chunk_id, content FROM chunks")}

    record = {
        "run": run_id,
        "tag": tag,
        "model": model,
        "prompt_set": prompt_set,
        "budget": budget,
        "verifier": verifier,
        "chunks": chunks,
        "status": "ok",
        "error": "",
    }
    vram_before = gpu_used_mib()

    class CountingLLM(Enricher.LLMClient):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.total = self._empty_stats()

        def reset_stats(self):  # called once per chunk by the manager
            self._fold()
            super().reset_stats()

        def _fold(self):
            for key, value in self.stats.items():
                self.total[key] += value

    try:
        with LlamaServer(model, budget, RESULTS / f"{run_id}.llama.log"), VramSampler() as vram:
            llm = CountingLLM(
                f"http://127.0.0.1:{PORT}/v1",
                timeout=float(os.environ.get("LLM_TIMEOUT_S", "240")),
                prompts=get_prompt_set(prompt_set),
            )
            if verifier == "legacy":  # the pre-verify.py checks for prose as well as math
                manager = Enricher.EnrichmentManager(db_path=str(scratch), llm=llm, validator=validator, judge=False)
            else:
                from qp_pipeline import verify

                judge = verify.D1Judge(os.environ["LIQUID_API_KEY"]) if verifier == "new+d1" else False
                manager = Enricher.EnrichmentManager(
                    db_path=str(scratch), llm=llm, validator=validator, verifier=verify.PairVerifier(), judge=judge
                )
            started = time.time()
            try:
                manager.enrich_single_file(file_id)
            except Enricher.LLMUnavailable as e:
                record["status"], record["error"] = "llm_unavailable", str(e)
            record["seconds"] = round(time.time() - started, 1)
            llm._fold()
            record["llm"] = {k: round(v, 1) if isinstance(v, float) else v for k, v in llm.total.items()}
        record["vram_peak_mib"] = vram.peak
        record["vram_before_mib"] = vram_before
    except Exception as e:  # server failed to start etc.
        record["status"], record["error"] = "failed", f"{type(e).__name__}: {e}"

    record["metrics"] = analyze(scratch, chunk_texts)
    (RESULTS / f"{run_id}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))
    write_samples(scratch, RESULTS / f"{run_id}.md", record)
    return record


# ---------------------------------------------------------------------------- metrics


def analyze(db_path: Path, chunk_texts):
    import sqlite3

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    qs = con.execute("SELECT * FROM chunk_questions").fetchall()
    rej = con.execute("SELECT * FROM chunk_rejections").fetchall()
    enrich = con.execute("SELECT COUNT(*) n FROM chunk_enrichments").fetchone()["n"]
    used = con.execute("SELECT COUNT(*) n FROM chunks WHERE should_use = 1").fetchone()["n"]

    reasons = {}
    for r in rej:
        key = re.sub(r"[\d.]+%?|\(.*?\)", "#", r["reason"] or "?").strip()
        key = re.sub(r"\s+", " ", key)
        reasons[key] = reasons.get(key, 0) + 1

    answers = []
    for q in qs:
        chunk = chunk_texts.get(q["chunk_id"], "")
        a_stems, c_stems, q_stems = _stems(q["answer_text"]), _stems(chunk), _stems(q["source_quote"] or "")
        answers.append(
            {
                "words": len(q["answer_text"].split()),
                "sentences": len(re.findall(r"[.!?](?:\s|$)", q["answer_text"])),
                "coverage_chunk": len(a_stems & c_stems) / max(1, len(a_stems)),
                "coverage_quote": len(a_stems & q_stems) / max(1, len(a_stems)),
                "meta_ref_q": bool(META_REF.search(q["question_text"])),
                "meta_ref_a": bool(META_REF.search(q["answer_text"])),
                "hedge": bool(HEDGE.search(q["answer_text"])),
                "quote_len": len(q["source_quote"] or ""),
            }
        )
    texts = [q["question_text"].lower() for q in qs]
    dups = sum(1 for i, t in enumerate(texts) if any(fuzz.token_sort_ratio(t, u) > 80 for u in texts[:i]))
    n = len(qs)

    def mean(key):
        return round(st.mean(a[key] for a in answers), 3) if answers else None

    return {
        "usable_chunks": used,
        "enriched_chunks": enrich,
        "accepted": n,
        "rejected": len(rej),
        "acceptance": round(n / (n + len(rej)), 3) if n + len(rej) else None,
        "rejection_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "metadata_failed_chunks": reasons.get("Metadata generation failed", 0),
        "difficulty": {d: sum(1 for q in qs if q["difficulty"] == d) for d in ("Easy", "Medium", "Hard")},
        "bloom_stem": bloom_counts(q["question_text"] for q in qs),
        "answer_words_mean": mean("words"),
        "answer_over_3_sentences": sum(a["sentences"] > 3 for a in answers),
        "grounding_chunk_mean": mean("coverage_chunk"),
        "grounding_chunk_min": round(min((a["coverage_chunk"] for a in answers), default=0), 3),
        "grounding_quote_mean": mean("coverage_quote"),
        "answers_below_0.7_grounding": sum(a["coverage_chunk"] < 0.7 for a in answers),
        "meta_reference_questions": sum(a["meta_ref_q"] for a in answers),
        "meta_reference_answers": sum(a["meta_ref_a"] for a in answers),
        "hedged_answers": sum(a["hedge"] for a in answers),
        "duplicate_questions": dups,
    }


def write_samples(db_path: Path, out: Path, record):
    import sqlite3

    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT q.*, c.chunk_index FROM chunk_questions q JOIN chunks c ON c.chunk_id = q.chunk_id ORDER BY c.chunk_index, q.question_id"
    ).fetchall()
    lines = [f"# {record['run']}", f"status: {record['status']}  accepted: {record['metrics']['accepted']}", ""]
    for q in rows:
        lines += [
            f"**[{q['difficulty']}] (chunk {q['chunk_index']}) {q['question_text']}**",
            f"- answer: {q['answer_text']}",
            f"- quote: {q['source_quote']}",
            "",
        ]
    out.write_text("\n".join(lines))


# ---------------------------------------------------------------------------- report


def _bloom_from_db(db_path: Path) -> dict:
    import sqlite3

    con = sqlite3.connect(str(db_path))
    try:
        return bloom_counts(r[0] for r in con.execute("SELECT question_text FROM chunk_questions"))
    finally:
        con.close()


def build_report(tag_filter: str = ""):
    runs = [json.loads(p.read_text()) for p in sorted(RESULTS.glob("*.json")) if p.name != "ingestion.json"]
    runs = [r for r in runs if tag_filter in r["tag"]]
    head = (
        "| run | model | prompts | budget | status | accepted | rejected | accept % | grounding (mean) | <0.7 | meta-ref Q/A | dup | ans words | "
        "E/M/H | R/U/A (stem) | min | s/accepted | VRAM peak |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    rows = []
    for r in runs:
        m = r["metrics"]
        secs = r.get("seconds", 0)
        per = round(secs / m["accepted"], 1) if m["accepted"] else "-"
        d = m["difficulty"]
        bloom = m.get("bloom_stem") or _bloom_from_db(RESULTS / f"{r['run']}.db")  # older runs: recompute
        rows.append(
            f"| {r['tag']} | {r['model']} | {r['prompt_set']} | {r['budget']} | {r['status']} | {m['accepted']} | {m['rejected']} | "
            f"{round(100 * m['acceptance']) if m['acceptance'] is not None else '-'} | {m['grounding_chunk_mean']} | {m['answers_below_0.7_grounding']} | "
            f"{m['meta_reference_questions']}/{m['meta_reference_answers']} | {m['duplicate_questions']} | {m['answer_words_mean']} | "
            f"{d['Easy']}/{d['Medium']}/{d['Hard']} | {'/'.join(str(bloom[k]) for k in BLOOM_LEVELS)} | "
            f"{round(secs / 60, 1)} | {per} | {r.get('vram_peak_mib', '-')} |"
        )
    text = head + "\n" + "\n".join(rows) + "\n"
    (RESULTS / "summary.md").write_text(text)
    return text


# ------------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--models", default="sharp-minicpm5")
    run.add_argument("--prompts", default="baseline")
    run.add_argument("--budgets", default="1024")
    run.add_argument("--chunks", default="core", help="core | smoke | comma-separated chunk_index values")
    run.add_argument("--tag", default="exp")
    run.add_argument(
        "--verifier",
        choices=["legacy", "new", "new+d1"],
        default="new",
        help="how question/answer pairs are checked (legacy = the checks before verify.py; new+d1 also "
        "sends every surviving pair to Liquid AI's D1, needs LIQUID_API_KEY)",
    )
    run.add_argument(
        "--cooldown", type=int, default=COOLDOWN_S, help="seconds to let the GPU rest after each run (0 = off)"
    )
    rep = sub.add_parser("report")
    rep.add_argument("--tag", default="")
    args = ap.parse_args()

    if args.cmd == "report":
        print(build_report(args.tag))
        return

    chunks = {"core": CORE_CHUNKS, "smoke": SMOKE_CHUNKS}.get(args.chunks) or [int(x) for x in args.chunks.split(",")]
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("ingestion:", ensure_base_db())
    from qp_pipeline.Enricher import AnswerValidator

    validator = AnswerValidator()
    combos = [
        (m, p, int(b)) for m in args.models.split(",") for p in args.prompts.split(",") for b in args.budgets.split(",")
    ]
    for i, (model, prompt_set, budget) in enumerate(combos):
        if i and args.cooldown > 0:
            print(f"\ncooling down {args.cooldown}s before the next run", flush=True)
            time.sleep(args.cooldown)
        print(f"\n=== {model} | {prompt_set} | budget {budget} | chunks {chunks}", flush=True)
        r = run_one(model, prompt_set, budget, chunks, args.tag, validator, verifier=args.verifier)
        m = r["metrics"]
        print(
            f"    {r['status']}  {r.get('seconds', '-')}s  accepted={m['accepted']} rejected={m['rejected']} "
            f"grounding={m['grounding_chunk_mean']} vram_peak={r.get('vram_peak_mib')} {r['error']}",
            flush=True,
        )
    print("\n" + build_report(args.tag))


if __name__ == "__main__":
    sys.exit(main())
