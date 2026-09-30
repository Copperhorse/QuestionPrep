# evals/

Scripts that measure model or prompt quality. They are **not** run by `pytest` or CI.

| Script | Needs | What it does |
|---|---|---|
| `eval_game_loop.py` | bge + NLI weights (GPU optional) | Scores the 34 labelled cases in `scoring_cases.py` with the real `LogicEngine`; writes `results/game_loop.json`. |
| `eval_pipeline_llm.py` | `llama serve` on :8080 | LLM-graded scoring with a reasoning model. |
| `eval_enrichment.py` | `llama` on PATH, GGUF models in `~/models`, bge / NLI weights, GPU | Compares LLMs × prompt sets × reasoning budgets (and `--verifier legacy|new|new+d1`) on the ingestion + enrichment pipeline using `corpus/attention_is_all_you_need.pdf`. Scratch databases only. Results in `results/enrichment/`; the write-up is [report.md](report.md). |
| `eval_mini_pipeline.py` | `llama serve` on :8080 | Mini pipeline: question + quote generation, quote guard, pass-2 answers, gate. |
| `build_gold_set.py` | the scratch databases from `eval_enrichment.py`, a labels file | Collects the question/answer pairs the runs accepted or rejected and merges in hand labels (good / bad / borderline) plus synthetic bad pairs, into `corpus/gold_qa.json`. |
| `eval_verifier.py` | bge weights (a llama model only with `--judge`) | Scores a verifier on the gold set: false-reject of good pairs, false-accept of real and synthetic bad pairs. `legacy` is the pre-`verify.py` checks, `new` is `qp_pipeline.verify`. |
| `eval_verifier_cases.py` | bge + NLI weights | Runs the old checks and `qp_pipeline.verify` on the 34 cases in `scoring_cases.py` (reference paragraph as the source; kinds such as paraphrase, contradiction, unrelated) and tabulates accepts by kind. |
| `eval_scoring.py` | bge + NLI weights | Calibrates the interview scorer (`LogicEngine`) on the 112 labelled answers of `scoring_answers.py` (real generated references): rank correlation with the grade, length-message rates, feedback by grade, a difficulty-adaptation replay; `--cases` also runs the 34 cases. Write-up: [scoring_report.md](scoring_report.md). |
| `eval_judges.py` | `transformers`; HHEM downloads its model repo, MiniCheck needs `uv run --with minicheck@…` | Scores support classifiers (HHEM-2.1-Open, MiniCheck, an extractive QA model, the NLI cross-encoder, Liquid AI's D1 via `LIQUID_API_KEY`) on the gold set. Results in `results/judges/`. |

Start the server the same way the app does, e.g.
`llama serve -m ~/models/Sharp-MiniCPM5-2B-Q8_K_M.gguf --port 8080 -ngl 99 --reasoning-budget 4096`.

The pass/fail versions live in `tests/`: `pytest -m gpu` (real scoring models) and `pytest -m llm` (llama smoke test).
