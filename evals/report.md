# Enrichment eval: models × prompt sets

Compares small local LLMs and prompt sets on the real ingestion + enrichment pipeline, using
`corpus/attention_is_all_you_need.pdf`. Produced by [eval_enrichment.py](eval_enrichment.py); raw
per-run data (JSON, accepted Q&A samples in `.md`, llama logs) is written to `results/enrichment/`,
which is git-ignored; the table below is the durable record and `eval_enrichment.py report`
regenerates the full one from a local run.

## Setup

- **Ingestion:** Docling → chunker → embeddings, run once into a scratch database (`base.db`,
  19 s, 44 chunks). The app's `data/` was never touched.
- **Enrichment:** each run copies `base.db`, starts `llama serve` for one model (context 8192, one
  slot, `--reasoning-budget 0`), and runs the real `EnrichmentManager` on five fixed body-text chunks
  (`chunk_index` 6, 9, 12, 15, 21) with the real `AnswerValidator` (bge + NLI). Accepted = passed
  the validator and the answer guard.
- **Models (all ≤ 4B, GGUF in `~/models`):** Sharp-MiniCPM5-2B (Q8), MiniCPM5-2B (Q8),
  LFM2.5-2.6B (Q6_K), Nanbeige4.2-3B (Q6_K_L).
- **Prompt sets** (`qp_pipeline/prompts.py`, chosen with `QP_PROMPT_SET`):
  `baseline` (the original prompts), `nohint` (baseline without the "reasoning steps of 5 words"
  line), `grounded` (extractive rules, short answers), `fewshot` (grounded + one worked example
  from an unrelated domain), `bloom_fewshot` (`fewshot` with the three tiers worded as Bloom's
  Remember / Understand / Apply-Analyze, see below), `combined` / `combined_fewshot` (question and
  answer from one call).
- **Grounding** = share of the answer's word stems that appear in the source chunk (1.0 = fully
  extractive). **meta-ref** counts questions/answers that say "the passage/text/…" or "according to".

**Caveats.** One run per cell, five chunks, 5–10 accepted questions per run: differences of one or
two accepted questions are noise. Only budget 0 (no reasoning) was compared; the 1024-token budget
was dropped after the first runs took about 20 minutes each. Runs were not repeated, so
run-to-run variance is unmeasured.

## Results (budget 0, five chunks)

| model | prompts | accepted / rejected | grounding | answer words | meta-ref Q/A | minutes |
|---|---|---|---|---|---|---|
| sharp-minicpm5 | **fewshot** | **10** / 9 | 0.946 | 12.1 | 0/0 | 15.1 |
| sharp-minicpm5 | grounded | 9 / 9 | 0.954 | 14.4 | 1/0 | 13.4 |
| lfm2.5-2.6b | fewshot | 9 / 10 | 0.883 | 21.8 | 2/2 | 1.5 |
| sharp-minicpm5 | baseline | 8 / 11 | 0.890 | 22.6 | 0/0 | 12.0 |
| lfm2.5-2.6b | grounded | 7 / 10 | 0.888 | 17.9 | 1/1 | 1.4 |
| sharp-minicpm5 | combined_fewshot | 7 / 9 | 0.961 | 9.6 | 2/0 | 7.2 |
| sharp-minicpm5 | nohint | 7 / 13 | 0.898 | 19.9 | 0/0 | 13.7 |
| minicpm5 | baseline | 7 / 15 | 0.827 | 18.7 | 1/1 | 12.9 |
| sharp-minicpm5 | combined | 6 / 8 | 0.925 | 12.0 | 0/0 | 6.6 |
| lfm2.5-2.6b | combined | 6 / 12 | 0.918 | 16.7 | 1/0 | 1.4 |
| lfm2.5-2.6b | combined_fewshot | 6 / 12 | 0.944 | 13.8 | 0/0 | 1.2 |
| lfm2.5-2.6b | nohint | 5 / 13 | 0.756 | 65.4 | 1/1 | 1.9 |
| lfm2.5-2.6b | baseline | 5 / 13 | 0.646 | 67.8 | 2/1 | 1.7 |
| nanbeige4.2-3b | baseline | 1 / 16 | 0.419 | 77.0 | 0/1 | 4.3 |

## Findings

1. **Prompts matter more than the choice between the two MiniCPM-class models.** For both models,
   moving from `baseline`/`nohint` to `grounded` or `fewshot` raised yield (LFM 5 → 7–9, Sharp
   8 → 9–10) and grounding (LFM 0.65 → 0.88, Sharp 0.89 → 0.95) and shortened answers to the
   intended "max 3 sentences" range. The baseline and `nohint` prompts let LFM write 65–68-word
   answers that drift outside the chunk.
2. **`fewshot` is the best single prompt set** on both models (10 and 9 accepted, no meta-references
   on Sharp). `grounded` is close behind, so most of the gain comes from the stricter extractive
   rules rather than from the example.
3. **Combined (one call per chunk) is faster but yields less.** It halves Sharp's time
   (about 7 min vs 15) but accepts 6–7 questions vs 9–10, and almost never produces Medium/Hard
   questions. Not recommended unless call count matters more than yield.
4. **Speed vs. quality:** LFM2.5 is about 9× faster than Sharp-MiniCPM5 (roughly 1.5 vs 13–15 min for
   the five chunks) because Sharp emits about 10× more completion tokens even with the reasoning budget at 0.
   With `fewshot`, LFM reaches 9 accepted vs Sharp's 10, but its answers are less grounded (0.88 vs 0.95)
   and two questions and two answers still say "the passage/text".
5. **Nanbeige4.2-3B is not usable here** (1 accepted, grounding 0.42, 77-word answers, highest VRAM at
   5.3 GB). Plain MiniCPM5 is a weaker version of Sharp-MiniCPM5 on the same prompts (7 vs 8, grounding 0.83 vs 0.89).
6. **Difficulty mix is skewed to Easy in every run** (for Sharp/`fewshot`: 9 Easy, 1 Medium, 0 Hard).
   No prompt set fixed this, so Hard questions are not being produced by these models.
7. **The validator is the main filter.** The dominant rejection reason in almost every run is
   `Why/How-question lacks causal/mechanism phrase` (6–8 per run for Sharp), followed by
   NLI-neutral answers for LFM/Nanbeige. That rule (`Enricher.py`, `AnswerValidator`) requires a
   causal word ("because", "through", "allows", …) in the *answer* to any question starting
   with "why"/"how". It pulls against the short, extractive answers the `grounded`/`fewshot`
   prompts ask for, so it likely discards otherwise good mechanism questions. I did not test
   this directly (no run with the rule relaxed), so treat it as a hypothesis.
8. **VRAM:** peak 3.0 GB (LFM) to 3.6 GB (Sharp/MiniCPM) with bge + NLI loaded, so all except
   Nanbeige (5.3 GB) leave plenty of room on an 8 GB card.

## Bloom + few-shot (`bloom_fewshot`)

`fewshot` produces almost only Remember-level questions, so `bloom_fewshot` rewords the three stored
tiers (the database only allows Easy/Medium/Hard) as Remember / Understand / Apply-Analyze, adds a
worked example for each tier and lets Hard answers run to 70 words. The run below used the same
chunks, budget and models as the `fewshot` rows above. **E/M/H** is the stored tier of the accepted
questions; **R/U/A** is a free, rule-based guess at the Bloom level from the question wording
(`bloom_stem` in `eval_enrichment.py`; noisy, use it to compare sets rather than to grade a question).

| model | prompts | accepted / rejected | grounding | answer words | E/M/H | R/U/A (stem) |
|---|---|---|---|---|---|---|
| sharp-minicpm5 | fewshot | 10 / 9 | 0.946 | 12.1 | 9/1/0 | 10/0/0 |
| sharp-minicpm5 | **bloom_fewshot** | **11** / 6 | 0.958 | 11.3 | 9/1/1 | 9/1/1 |
| lfm2.5-2.6b | fewshot | 9 / 10 | 0.883 | 21.8 | 6/2/1 | 7/0/2 |
| lfm2.5-2.6b | **bloom_fewshot** | 7 / 12 | 0.913 | 21.4 | 6/1/0 | 5/1/1 |

**Verdict: `bloom_fewshot` is not adopted; `fewshot` stays the default.** The criteria fixed before
the run were: accepted within 1–2 of `fewshot`, grounding still about 0.9 or higher, and clearly more
non-Easy questions (at least 3 of about 10). The first two held (Sharp +1, LFM −2; grounding 0.96 and
0.91). The third did not: Sharp went from 1 to 2 non-Easy questions and LFM from 3 to 1, which is
within noise, and the only Hard question (Sharp) is a clumsy two-part question, not a scenario. The
prompt change did not change the level of the questions the models write.

**Why the level does not move.** The rejection table records the tier of every rejected candidate:

| run | Medium accepted / rejected by why-how rule | Hard accepted / rejected by why-how rule |
|---|---|---|
| sharp-minicpm5 / fewshot | 1 / 3 | 0 / 3 |
| sharp-minicpm5 / bloom_fewshot | 1 / 2 | 1 / 0 (1 refused in pass 2) |
| lfm2.5-2.6b / fewshot | 2 / 2 | 1 / 1 |
| lfm2.5-2.6b / bloom_fewshot | 1 / 2 | 0 / 1 |

Two separate things limit Medium/Hard output, and neither is fixed by wording:

1. **The models write few Hard candidates in the first place** (2–3 per run for Sharp, out of 5 chunks).
   These are 2–3B models; asked for a scenario grounded only in the chunk, they mostly write a fact question.
2. **The `AnswerValidator` rule** "a question starting with why/how needs a causal word in the
   *answer*" rejected 6 of the 7 Medium/Hard candidates in Sharp/`fewshot`, and it also rejects short
   extractive answers to Easy "how …" questions (2–3 per run). Because the `grounded`-family prompts
   ask for short extractive answers, the rule and the prompts pull against each other. Still one run
   per cell, so this is strong evidence, not proof.

**Next step if question level matters:** test the validator rule relaxed (for example, check for a
causal word in the source quote instead of the answer) with `fewshot` and `bloom_fewshot`, and repeat
each cell 2–3 times. A larger model is the other lever, but only models up to about 4B are registered in the harness because bge, NLI and Docling share the 8 GB GPU.

## Recommendation

- **`fewshot` is now the default** (`QP_PROMPT_SET`); `baseline` stays available and is pinned by a
  golden test.
- Use **Sharp-MiniCPM5** when quality matters and **LFM2.5** for quick iteration.
- Follow-ups worth doing: repeat the top three cells (Sharp/`fewshot`, Sharp/`grounded`,
  LFM/`fewshot`) 2–3 times to measure variance; try a reasoning budget on them; test the why/how
  validator rule (relaxed or checked against the quote) and find out why Hard questions are missing.

## Reproducing

```
uv run python evals/eval_enrichment.py run --models sharp-minicpm5 --prompts fewshot --budgets 0 --tag s2
uv run python evals/eval_enrichment.py report
```

A 300 s GPU cooldown runs between runs by default (`--cooldown 0` to disable).
