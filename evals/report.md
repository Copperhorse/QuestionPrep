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
   this when I wrote it; the new verifier (below) drops the rule and the held-out run supports it: Sharp's
   Medium + Hard questions went from 1 to 5.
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

## Reasoning budget 2048 (`fewshot`)

Same chunks and prompt set as the budget-0 `fewshot` rows, with `--reasoning-budget 2048`.

| model | budget | accepted / rejected | grounding | answer words | E/M/H | R/U/A (stem) | completion tokens | minutes |
|---|---|---|---|---|---|---|---|---|
| lfm2.5-2.6b | 0 | 9 / 10 | 0.883 | 21.8 | 6/2/1 | 7/0/2 | 4,633 | 1.5 |
| lfm2.5-2.6b | 2048 | 6 / 15 | 0.901 | 20.0 | 5/1/0 | 4/1/1 | 36,385 | 10.2 |
| sharp-minicpm5 | 0 | 10 / 9 | 0.946 | 12.1 | 9/1/0 | 10/0/0 | 48,632 | 15.1 |
| sharp-minicpm5 | 2048 | 9 / 7 | 0.918 | 14.7 | 7/1/1 | 8/1/0 | 41,339 | 12.8 |

- **Reasoning did not help.** LFM wrote 8× more tokens, took 7× longer and accepted fewer questions (6 vs 9);
  its rejections rose from 10 to 15. Sharp was unchanged within noise (9 vs 10) and no better on level:
  8 of its 9 accepted questions are Easy/Remember-style, and its one Hard question ("What causes dot
  products to get large in attention?") is a plain fact question.
- **Sharp's budget setting appears to have no effect.** It used about 1,250 completion tokens per call at
  budget 0 and about 1,290 at 2048, whereas LFM's per-call tokens went from about 120 to about 890. So for
  Sharp the two rows are close to two runs of the same configuration, and their 10 vs 9 gap is a rough
  measure of run-to-run noise. I did not find out why the flag does not limit Sharp (the llama logs do not
  record it).
- **The validator is still the main filter.** The why/how causal-word rule again rejected most Medium
  candidates (2 of Sharp's 4 and 3 of LFM's 6 Medium candidates at 2048), so extra thinking cannot
  reach the questions it would improve.
- **Conclusion:** keep budget 0 for LFM (cheaper and better). For Sharp the budget makes no difference.

## Verifying question/answer pairs

**Why.** Reading the 35 pairs the old checks rejected in the four best runs, about 25 were correct and grounded
("How many layers are in the encoder? — 6 layers" was rejected for having no causal word). The old checks also let
some bad pairs through: an answer that restates the question, or "what is the purpose of X?" answered with a
description of X. `qp_pipeline/verify.py` replaces the quote guard, the answer/quote swap and the validator gates for
prose chunks (math keeps the old validator). Details are in its docstring and in
[docs/architecture.md](../docs/architecture.md).

**Gold set** (`corpus/gold_qa.json`, built by `build_gold_set.py`): 277 distinct question/answer pairs collected from
the runs above, each read against its chunk by one reviewer (248 good, 15 bad, 14 borderline, which are left out of
the rates), plus 99 synthetic bad pairs made from good ones (a changed number, an appended invented sentence, a
swapped technical term, an answer from another chunk, a reworded question).

| Checks | Good pairs discarded | Real bad accepted | Synthetic bad accepted |
|---|---|---|---|
| Old (quote guard + validator) | 151/248 (61%) | 5/15 | 8/99 |
| New (`verify.py`) | 6/248 (2%) | 5/15 | 4/99 |

Read this table with care. The 61% is the cost of *lost yield*, found by reading rejections before anything was
built; it says nothing about how good the kept pairs are. The new checks' other two numbers are optimistic: the rules
(purpose markers, the "how many" rule, sentence-length floor, similarity threshold) were shaped by the mistakes seen
in these same pairs, the synthetic negatives are the very failures the rules target, only 15 real bad pairs exist,
and the labels are one person's. The five real bad pairs still accepted are grounded answers that do not answer the
question, circular reasoning, and one wrong source (a decoder answer that quotes the encoder).

**Judges for what is left.** Every judge run locally, LLM or encoder, failed to earn its place, so the pipeline runs the deterministic checks alone; the one exception found afterwards is Liquid AI's D1 decision model, below (an external API; it is now an optional judge, off by default).

| Judge | Good accepted | Real bad accepted | Synthetic bad accepted | Cost | Note |
|---|---|---|---|---|---|
| LFM2.5-2.6B (yes/no prompt, then an evidence-first prompt) | 60/60 | 15/15 | 30/30 | 0.6–1.3 s/call | says yes to everything, including synthetic pairs it never wrote, so self-grading alone does not explain it |
| Sharp-MiniCPM5, verdict `answers_question` | 29/30 | 11/15 | 12/20 | 24 s/call | precise but catches almost nothing |
| Sharp-MiniCPM5, verdict `supported` | 16/30 | 6/15 | 2/20 | same call | rejects about half of the good pairs |
| HHEM-2.1-Open, premise = chunk (threshold set for ≤3% false-reject) | 241/248 | 13/15 | 24/99 | 0.30 s/pair, CPU | AUROC 0.72 vs real bad, 0.90 vs synthetic bad |
| HHEM-2.1-Open, premise = quote only | 241/248 | 15/15 | 85/99 | 0.11 s/pair | premise too narrow: worse (AUROC 0.58 / 0.79) |
| **D1** (Liquid AI `d1:free`), `min(supported, answers_question)`, premise = chunk (threshold 0.867) | 241/248 | 4/15 (**0/15** with the deterministic layers) | 1/99 (**0/99** with the layers) | 1.9 s/pair wall, 4 parallel calls | an external API; AUROC 0.95 vs real bad, 0.999 vs synthetic bad |
| Extractive QA (`deepset/roberta-base-squad2`) | 241/248 | 15/15 | 99/99 | 1.5 s/pair | the 3%-false-reject threshold falls to 0: no effect |

Of the 5 real bad pairs the new checks accept, Sharp's `answers_question` caught none and `supported` caught 3, but
`supported` also rejects 12 of the 28 good pairs the checks accept (43%). HHEM on top of the new checks lowers
synthetic false-accepts from 4 to 1 and leaves the real ones at 5, at the price of about 6 more good pairs lost
(236/248 kept instead of 242). Support classifiers cannot see "grounded but does not answer the question" by design.
The Sharp rows come from a 65-pair sample and cost 24 s per call, so a judge on every pair would add minutes per file.
The judge scoring code stays in `eval_verifier.py --judge` for trying other models.

**D1, the decision model from Liquid AI** (`evals/eval_judges.py score --model d1`, `d1-check`; `d1:free` at
`POST https://api.liquid.ai/decisions/v1/systemone`; it returns a calibrated yes/no probability with zero generated
tokens, and the docs list "LLM-as-judge replacement" as an intended use). Per pair it is asked two yes/no questions with
the whole chunk as the source, phrased once and not tuned: *"Is every claim made in the ANSWER stated in or directly implied
by the SOURCE?"* and *"Does the ANSWER directly give the specific thing the QUESTION asks for?"*; a pair passes when the
lower probability is at least 0.867 (the value that keeps 97% of the good gold pairs). Results:
- **Gold set:** AUROC 0.95 against the real bad pairs and 0.999 against the synthetic ones. With the deterministic layers
  first, 0 of 15 real bad pairs (they accepted 5) and 0 of 99 synthetic bad pairs (they accepted 4) get through. It accepts
  none of the 30 "not an answer" or 24 "restates the question" pairs on its own, the two kinds nothing else caught. The price
  is 7 more good pairs rejected (235 kept of 248, against 242).
- **Out of sample** (`d1-check`, threshold fixed beforehand): of the 29 accepted pairs from the `s5` generation runs it
  removes all 3 that I had read as wrong or weak (the conflated "modification", "what are the positional encodings" answered
  with their dimension, "composed of learned and fixed choices") and keeps all 26 fine ones.
- **The 34 game-loop cases:** accepts 5/5 paraphrases, the "different terminology" case (rejected by the old checks and by
  `verify.py`), the verbatim copy; rejects all contradictions, unrelated and hallucinated answers and the one-word
  "added to instead of multiplied by" error (`supported` 0.02); rejects the 5 "detailed" answers (true extra facts, right
  for a reference answer) and the 5 vague ones; accepts 3 of the 5 cut-off answers (they are true statements, cut-off
  is the scorer's job).
Caveats: the threshold was chosen on the gold set; the two question phrasings were fixed before the first run and never
changed; 15 real bad pairs and 29 held-out pairs are small samples, and every label is mine. D1 is a network call: the
chunk, question and answer would leave the machine (the app is otherwise fully local), it needs an API key, `d1:free`
has undocumented rate limits, and a first call took about 9 s. So it ships as an optional judge, off by default (`QP_VERIFY_JUDGE=d1`, `verify.D1Judge`), not as part of the standard pipeline.

**Published benchmarks for the classifier candidates** (different benchmarks, not directly comparable; none tests
short extractive answers against one quote):

| Model | Size | Result | Source |
|---|---|---|---|
| MiniCheck-Flan-T5-Large | 770M | 74.7 average balanced accuracy on LLM-AggreFact | [MiniCheck paper](https://arxiv.org/abs/2404.10774) |
| MiniCheck-RoBERTa-Large | 355M | 72.7 on LLM-AggreFact; 68.8 claim-wise / 62.5 summary-wise on Vectara's suite | same; [Vectara 2025](https://arxiv.org/abs/2505.04847) |
| AlignScore-large | 355M | 70.4; 65.2 / 58.3 on Vectara's suite | same |
| HHEM-2.1-Open | 110M | 67.1 claim-wise / 65.8 summary-wise on Vectara's suite (no LLM-AggreFact figure found) | [Vectara 2025](https://arxiv.org/abs/2505.04847), [model card](https://huggingface.co/vectara/hallucination_evaluation_model) |
| GPT-4, zero-shot | n/a | 75.3 on LLM-AggreFact | MiniCheck paper |

**NLI as a contradiction-only veto.** The old NLI gate was dropped for rejecting correct answers as "neutral", but
its contradiction verdict on its own was never tested, so it was, with the same cross-encoder
(`cross-encoder/nli-deberta-v3-xsmall`, score = 1 − P(contradiction)). Decision rule, fixed beforehand: keep it only
if it vetoes at most 2 of the 242 good pairs the new checks accept and removes at least 2 of the 5 real bad pairs
they accept, or at least 1 of the 3 wrong or weak pairs in the held-out LFM run. Result: at 0–2 good pairs vetoed it
removes **0 of 5** real bad pairs and flags **0 of 3** held-out pairs, with the chunk or the quote as the premise; it
first removes one real bad pair after 5 good pairs are lost. With the quote as premise it scores the real bad pairs
*higher* than the good ones (AUROC 0.34). So there is no NLI gate in the prose path, and none was added.

**On the game-loop test cases** (`scoring_cases.py`, `eval_verifier_cases.py`; 34 cases in 5 domains, the cases that
tested the interview scorer, formerly `test_game_loop.py`). Each has a reference paragraph and a user answer of a known
kind. Here the reference is the source, the question is "Explain <domain>.", and the verifier is run unchanged:

| Kind | Should | n | Old checks accept | New verifier accepts |
|---|---|---|---|---|
| paraphrase | accept | 5 | 3 | 1 |
| terminology (different words, same meaning) | accept | 1 | 0 | 0 |
| verbatim | accept | 1 | 1 | 1 |
| contradiction | reject | 5 | 0 | 0 |
| unrelated | reject | 5 | 0 | 0 |
| hallucinated | reject | 1 | 0 | 0 |
| critical error (one word changed) | reject | 1 | 0 | 1 |
| detailed (adds true facts not in the source) | not scored | 5 | 0 | 0 |
| vague / cutoff | not scored | 10 | 10 | 9 |

So on long free-text answers the new verifier is *worse* than the old chain: it accepts 2 of the 7 answers that should
pass (old: 4) and 1 of the 12 that should fail (old: 0). Reading the cases:
- It rejects meaning-preserving rewrites because its support check is lexical. "Two hosts" and "three distinct
  subspaces" are true but the number is not literally in the source; a paraphrase that swaps most verbs fails the
  unfamiliar-words check; and the technical-term check fires on inflected common verbs ("calculates", "dictates",
  "stabilizes" are split into pieces by the embedding tokenizer). This costs yield, not correctness.
- It cannot see a one-word semantic change. The critical-error case says the weights are *added to* the Value matrix
  instead of *multiplied by* it; every word is in the source, so it passes. The old chain rejected it (NLI contradiction
  0.85), the only case in this suite where NLI helped, and only when the whole reference is the premise: with a
  one-sentence quote the old chain accepts it too. The synthetic negatives in the gold set changed numbers and terms but
  never a verb or operator, so the gold set did not measure this.
- Both reject all 5 "detailed" answers (extra facts, numbers such as 150 and 300 ms that are not in the reference), which
  is right for a generated reference answer.
- The choice of quote barely matters to the new verifier (2 of 7 either way), because support is judged against the
  whole source; it matters a lot to the old chain (4 of 7 falls to 1 of 7 with a one-sentence quote).

What this means: the verifier is built for the short extractive answers the prompts ask for (the gold set and the
held-out runs). It is not a paraphrase-tolerant grader, and a swapped verb passes. Nothing was changed in response.

MiniCheck itself was not run here. `convaiinnovations/laya-typed-decisions` was considered and rejected: its model
card says it is a classifier for four synthetic decision workflows and "cannot assess factuality/entailment".

## Held-out run (`s5`): old checks vs new checks

The gold-set numbers were tuned on the same pairs, so `fewshot` was run again on both models with the new checks
(`--verifier new`), same prompt, chunks and budget as `s2`. I read every accepted pair against the chunk.

| Model | Checks | Accepted | Fine | Wrong / weak | Medium + Hard | Grounding |
|---|---|---|---|---|---|---|
| LFM2.5-2.6B | old (s2) | 9 | 8 | 1 | 3 | 0.883 |
| LFM2.5-2.6B | new (s5) | 14 | 11 | 3 | 4 | 0.940 |
| Sharp-MiniCPM5 | old (s2) | 10 | 9 | 1 | 1 | 0.946 |
| Sharp-MiniCPM5 | new (s5) | 15 | 15 | 0 | 5 | 0.975 |
| Total | old → new | 19 → 29 | 17 → 26 | 2 → 3 | 4 → 9 | |

- **Old checks' bad pairs:** LFM's answer that restates its question, and Sharp's "a third sub-layer" for "what
  sub-layer does the decoder add?". LFM wrote the restating question again in `s5` and the new checks rejected it;
  Sharp did not write the other one again.
- **New checks, LFM:** one conflation (the "modification" to decoder self-attention is described as the offset
  embeddings, not the masking), one question answered with the wrong fact ("what are the positional encodings used?"
  answered with their dimension), and one misreading ("composed of learned and fixed choices"). None can be caught
  by the rules here. One good pair was rejected: "1/√d_k" for "divide by √d_k".
- **New checks, Sharp:** all 15 accepted pairs are fine; the 5 rejections are two Pass-2 refusals, a restated
  question, an invented quote and a "purpose" answer that states no purpose, all correct.

**Net effect:** more good questions (+9 across the two runs), Medium + Hard questions about doubled (mostly Sharp,
after the why/how keyword rule was dropped), grounding up, stored quotes now verbatim, and wrong or weak pairs about
flat in number (2 → 3). It is not zero, and it is not proof of better quality: single runs, five chunks, one
labeller, and the LFM run shows a failure type (conflating two facts) that verification of this kind cannot see.
Bloom-level control, the reasoning budget and every judge gave no gain and were not adopted.

## Recommendation

- **`fewshot` is the default** (`QP_PROMPT_SET`); `baseline` stays available and is pinned by a golden test.
- **The new verifier is on** for prose chunks; there is no judge in the pipeline. The only one that helped is D1 (an external API, see above); it is available as an optional judge and is off by default.
- Use **Sharp-MiniCPM5** when quality matters and **LFM2.5** for quick iteration; LFM still writes conflated answers.
- **Not tried, and the most likely next lever:** a larger generator. `~/models` also holds `LFM2.5-8B-A1B` and
  `deepanalyze-8b` (both about 5 GB, within the 8B limit) and the Spark-X2.5-4B models; the conflation errors look
  like a capacity limit of 2–3B models. Also untested: MiniCheck, and a judge-by-generator table to separate
  self-grading bias from a weak judge.
- Repeat the top cells 2–3 times to measure run-to-run variance before trusting differences of one or two questions.

## Reproducing

```
uv run python evals/eval_enrichment.py run --models sharp-minicpm5 --prompts fewshot --budgets 0 --tag s5 --verifier new
uv run python evals/eval_enrichment.py report
uv run python evals/eval_verifier.py                       # old vs new checks on the gold set
uv run python evals/eval_judges.py score --model hhem      # then: eval_judges.py report
```

A 300 s GPU cooldown runs between runs by default (`--cooldown 0` to disable).
