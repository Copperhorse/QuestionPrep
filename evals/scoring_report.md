# Scoring calibration

Calibrates the interview scorer (`LogicEngine.analyze_response` and the difficulty rule in `InterviewSession.evaluate_turn`,
`packages/qp-pipeline/src/qp_pipeline/game_loop.py`) on the reference answers the pipeline really generates.
Harness: [eval_scoring.py](eval_scoring.py). Labelled data: [scoring_answers.py](scoring_answers.py).

## Why

The scorer's length guard (`LENGTH_RATIO_MIN = 0.85`, `LENGTH_RATIO_MAX = 1.5`) and its 34 test cases
(`scoring_cases.py`) assume ~65-word reference answers (64–82 words). The default prompt set (`fewshot`) produces
16–19-word references (Sharp 16, LFM 19), so a normal answer is almost always "too long" or "too short" relative to the
reference. I made `fewshot` the default without checking this interaction.

## Data and its limits

16 real (question, reference) pairs from `corpus/gold_qa.json` (chunks 6, 9, 12, 15, 21; all three tiers; references of
8–27 words), 7 answers each = 112 answers, graded 0–3 (3 correct, 2 mostly correct, 1 weak/partial/cut off/true but off
the question, 0 wrong or unrelated). Kinds: concise, full, paraphrase, mostly, partial, wrong, related, vague, cutoff,
unrelated. Split by question: 11 questions (77 answers) for calibration, 5 (35 answers) held out.

**Every answer and grade was written by one reviewer (Claude), not collected from users, and all questions come from one
paper.** Real answers can be appended in `scoring_answers.HUMAN_ANSWERS`; 30 real ones would be worth more than these.

## Baseline (scorer unchanged)

| | Calibration (77) | Held out (35) |
|---|---|---|
| Spearman(similarity, grade) | 0.71 | 0.53 |
| P(correct scores above wrong) | 0.95 | 0.87 |
| P(correct scores above weak) | 0.81 | 0.79 |
| Correct or mostly-correct answers given a length message or penalty | **31 / 42** | **15 / 18** |
| Wrong or unrelated answers scoring ≥ 0.6 | 0 / 16 | 1 / 5 |
| Cut-off answers scoring ≥ 0.55 | 1 / 2 | 3 / 3 |
| Mean similarity of correct answers: short (<15 words) / medium / long (40+) | 0.55 / 0.79 / 0.89 | 0.54 / 0.75 / 0.73 |

- **The length guard misfires on almost every correct answer.** Of 31 flagged calibration answers, the feedback is "longer than
  the reference… check that you have not introduced incorrect details" for 12 grade-3 answers and "cut off" for 19 (including
  5 of 16 *wrong* answers, which are merely short). A correct one-word answer ("Six.") against a 13-word reference is
  multiplied by `ratio / 0.85`, about 0.05.
- **Correct concise answers score low** (0.55 against 0.89 for full answers) for the same reason plus the short-text effect of
  the embedding and NLI stages.
- **Difficulty adaptation cannot reach Hard reliably.** Eight correct answers in a row reach Hard in only 203/300 replays
  (median turn 5) because correct answers average 0.70 against a 0.75 threshold. Eight wrong answers reach Easy at turn 2;
  an alternating correct/wrong session stays at Medium, as it should.
- **The 34 long-reference cases** (`scoring_cases.py`): 28 in band. The 4 out-of-band "cut-off" cases score 0.82–1.0
  (expected ≤ 0.55): all five end on a dangling function word or a truncated word ("…and passed through a soft",
  "…sends an"), which the length ratio alone does not see. "Correct but different terminology" scores 0.28 (expected ≥ 0.5).

## Decision rule (written before any change)

Keep the change set only if, on the **calibration** split:
1. correct or mostly-correct answers with a length message or penalty fall from 31/42 to at most 4/42;
2. cut-off answers score ≤ 0.55 (2/2 here) and at least 4 of the 5 cut-off cases of the 34-case suite do;
3. Spearman stays ≥ 0.70 and "correct above wrong" and "correct above weak" do not fall by more than 0.03;
4. the 34 cases stay at 28 in band or better.
Then check the **held-out** split once: criteria 1–3 must hold within 0.05 of the calibration numbers, otherwise revert.
A further change, scoring with the question included for concise answers, is adopted only if Spearman rises by at least
0.03 with no regression on the 34 cases, decided after the guard fix.
