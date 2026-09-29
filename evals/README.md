# evals/

Scripts that measure model or prompt quality. They are **not** run by `pytest` or CI.

| Script | Needs | What it does |
|---|---|---|
| `eval_game_loop.py` | bge + NLI weights (GPU optional) | Scores the 34 labelled cases in `scoring_cases.py` with the real `LogicEngine`; writes `results/game_loop.json`. |
| `eval_pipeline_llm.py` | `llama serve` on :8080 | LLM-graded scoring with a reasoning model. |
| `eval_enrichment.py` | `llama` on PATH, GGUF models in `~/models`, bge / NLI weights, GPU | Compares LLMs × prompt sets × reasoning budgets on the ingestion + enrichment pipeline using `corpus/attention_is_all_you_need.pdf`. Scratch databases only. Results in `results/enrichment/`; the write-up is [report.md](report.md). |
| `eval_mini_pipeline.py` | `llama serve` on :8080 | Mini pipeline: question + quote generation, quote guard, pass-2 answers, gate. |

Start the server the same way the app does, e.g.
`llama serve -m ~/models/Sharp-MiniCPM5-2B-Q8_K_M.gguf --port 8080 -ngl 99 --reasoning-budget 4096`.

The pass/fail versions live in `tests/`: `pytest -m gpu` (real scoring models) and `pytest -m llm` (llama smoke test).
