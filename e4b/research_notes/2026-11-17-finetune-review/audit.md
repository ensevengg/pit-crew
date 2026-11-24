# Audit of the E4B fine-tuning work and what the project has missed (2026-11-17)

Scripts: `research_notes/2026-11-17-finetune-review/audit/` (`show_other.py`, `e4b_loc.py`, `winners.py`). CPU only, read-only on data.
"Judgement" marks my reading, not a measurement.

## Headline

- **The fine-tuning loop trains and measures the step after localization, but localization is where E4B fails.** In 200 failed E4B task runs on `eval/kaggle40.txt` (6 local runs), 80 (40%) edited only non-gold files and 35 (18%) edited a gold file but no gold hunk. Only 64 (32%) touched the gold lines. The headroom prefix hands the model the gold search and the gold read for free, so it can only ever measure the 32% bucket.
- **The metric that judged both fine-tunes runs on about 8-10 effective tasks and misses about 40% of correct edits.** "Flat" (18 vs 20) is unreadable; "worse" for SFT holds up.

## 1. Is `edit_ok` measuring the right thing?

- Grades across the 236 samples (59 holdout episodes x 4):

| Arm | edit_ok | edit_other | not_edit | edit_fail | Tasks with an edit_ok |
|---|---|---|---|---|---|
| base | 20 | 112 | 82 | 22 | 8 |
| t6-r16 (SFT) | 13 | 174 | 2 | 47 | 4 |
| rs-r16 | 18 | 141 | 55 | 22 | 10 |

- **I read 40 `edit_other` samples (20 base, 20 rs-r16, one per task) against the gold edit and the issue** (judgement):
  - Equivalent to gold (same behaviour, other AST): 10. Examples: `if new_array_value and ...` vs `len(...) != 0` (toml-sort-36); `len(str(n))` for a digit counter (reframe-3339); a loop vs a list comprehension (emsarray-126); a month-12 branch vs `relativedelta` (pypistats-41).
  - Plausible alternative fix (would likely pass, unsure on test specifics): 7. Examples: skip names not in config (otoole-71), `except TypeError: str(v)` instead of a fixed placeholder string (pyrollbar-213).
  - Partial or first step of a multi-edit fix: 10. Examples: copies 1 of 3 attributes (pyquil-1477); the first of 3 Matrix edits (apprise-1128).
  - Wrong or nonsense: 13.
  - By arm: base 8 of 20 correct or plausible, rs-r16 9 of 20.
- **I also read 16 `edit_other` from t6-r16:** 0 equivalent, 2 partial, 14 wrong (undefined names, deleted imports that are still used, broken `__init__`). So the SFT verdict stands: it edits more often and worse.
- **Lenient rate, if about 40-45% of `edit_other` counts** (n=20 per arm, 95% CI roughly 20-65%):
  - base about 20 + 45 = 65 of 236 (28%)
  - rs-r16 about 18 + 63 = 81 (34%)
  - t6-r16 about 13-24 (6-10%)
- **rs-r16 may be a modest gain that `edit_ok` hides:** it cut `not_edit` from 82 to 55, and the extra edits split between plausible and wrong. This is unproven at this sample size.
- **`edit_ok` is too strict and also too lenient:**
  - Too strict: about 40% of `edit_other` is correct by reading.
  - Too lenient: 24 of 59 headroom episodes need 2-4 edits, and matching any one of them counts as a win, though the task isn't solved.
- **The `not_edit` grade is not a failure.** A model that reads once more before editing is behaving sensibly. On train episodes, `not_edit` rises with the number of gold edits: 31% at 1 edit, 43% at 2, 52-68% at 4-5. The gold prefix shows only the region of the first edit, so reading more is often the right move.
- **Concentration:**
  - 3 tasks (`pre-commit-hooks-487`, `pysox-104`, `unyt-548`) produce 12 of base's 20 wins and 11 of rs-r16's 18.
  - The 18 vs 20 difference comes from about 4 tasks (rs gained 3, lost 1). That is noise.
- **Real tests instead (estimate):**
  - 35 of the 59 headroom episodes are single-edit, so the model's edit alone is the whole patch. Run their `FAIL_TO_PASS` in the SWE-rebench image (`docker_image` is in every episode).
  - For multi-edit episodes: apply the model's edit plus the gold edits that don't overlap it, then run the tests. This gives "first edit right" with tests as the judge.
  - Cost (judgement):
    - 59 images at roughly 1-2 GB each, so 60-120 GB. The disk has 1.2 TB free.
    - Pull time 1-3 h, depending on Docker Hub speed.
    - About 236 test runs at 10-60 s, so 1-3 h of CPU.
    - About half a day of code (the test command per repo comes from SWE-rebench metadata).
    - No GPU: the samples already exist.
  - The same grader can relabel the 6,368 RS samples, which recovers winners that `edit_ok` threw away (2,826 `edit_other`). The RS set is currently biased to tiny, gold-identical edits (see 3).

## 2. Is the headroom setup realistic?

- **E4B failure split** (`e4b_loc.py` on `e4b-k11`, `e4b-k12`, `e4b-loc-base1/2`, `e4b-loc-k22-1/2`; 240 runs, 40 solved, 200 failed):

| Failure | Runs | Share | Read a gold file at all |
|---|---|---|---|
| Edited only non-gold files | 80 | 40% | 11 of 80 |
| Edited a gold file, no gold hunk touched (wrong function) | 35 | 18% | 35 |
| Touched gold hunk, wrong or partial fix | 64 | 32% | 64 |
| Empty patch | 21 | 10% | 16 |

- First `edit_file` in a non-gold file: 88 of 199 failed runs that edited.
- **69 of the 80 wrong-file runs never opened a gold file,** so they are search failures, not edit failures. The headroom prefix removes exactly this step.
- **What the fine-tune can address at best:** the 32% bucket. If it lifted first-edit correctness there by a third (generous), that is about 0.32 x 0.33 x 34 failed tasks of 40, so about 3-4 public tasks. On hidden tasks (half the solve rate) it is about 1-2 of 58. At the measured 8% to 6% (SFT) and flat (RS) results, it is about 0.
- **The prefix is also unlike a real run:**
  - The gold path has a median of 1 search and 1 read before the edit. Real E4B runs make the first edit at call 5-6 after their own exploration.
  - Earlier thoughts in the prefix are teacher notes (median about 380 chars), while E4B's own reasoning per turn has a median of 3,534 chars (headroom base).
  - In real runs the history is the model's own long thoughts. The prefix is off-distribution for both base and adapter. Its direction is unknown (judgement: it likely inflates headroom, since the right file and lines are pre-chosen).
- **Public tasks flatter E4B's localization:** they are fastapi and rich, which it has likely memorized. k22's locator gained +3.5 locally and drew 2 against 4 on hidden tasks. On private repos the wrong-file share is likely higher than 40% (judgement).

## 3. Where episodes are hard (RS on 1,592 train episodes, 4 samples at temperature 0.6)

| Slice | Episodes | Episodes with a win | Samples `edit_ok` | `not_edit` |
|---|---|---|---|---|
| 1 gold edit | 909 | 20% | 12.5% | 31% |
| 2 edits | 381 | 12% | 5.8% | 43% |
| 3 edits | 144 | 4% | 2.4% | 56% |
| 4-6 edits | 158 | 8% | 4.2% | 55% |
| Multi-file | 133 | 11% | 5.6% | 60% |
| 1 edit, 3 or fewer changed lines | 560 | 28% | 17.7% | 29% |
| Smallest gold edit 1 line or less | 782 | 21% | 12.7% | 41% |
| Smallest gold edit 8+ lines | 158 | 6% | 1.7% | 38% |

- Winners vs non-winners (medians): changed lines in total 2 vs 5, largest edit 1 vs 4 lines, gold edits 1 vs 1 (means 1.4 vs 1.8). Prefix size is barely different (8.3k vs 9.2k chars), as are reads (1 vs 1) and issue length (976 vs 1,135 chars).
- **The model wins on one-line fixes and loses on anything bigger.**
  - Multi-edit episodes lose mostly to `not_edit`: the model wants more context. That is not "graded on one while the task needs several".
  - On large single edits it loses to `edit_other`: the edit is different, and per section 1 often correct.
- **RS winners are biased:**
  - They are mostly 1-3-line edits.
  - Their reasoning is shorter than average: a median of 2,426 chars, against 3,534 for base headroom samples.
  - Training on them teaches "short thought, small edit". That is the easy part the model already does.

## 4. Is E4B worth it? (money, judgement where marked)

- **Main board:** top 0.29 (17 of 58), and 0.24 is held by about 12 teams. The k13 family's mean is 11.0 (0.19), rank about 500. Reaching a prize needs about +6 tasks of mean. No lever in 23 rounds has shown more than about +1. **Expected prize value of more 31B work: about $0** (judgement).
- **Second 31B final pick:** worth +0.87 expected private tasks (AGENTS.md). That changes a rank around 500, not money. So using one final pick on E4B costs essentially nothing.
- **Small-model bonus ($10,000):**
  - Board on 2026-11-10: 0.12 (1 team), 0.10 (18), 0.08 (84). The leaders show best-of-many draws.
  - Our E4B draws are 4 and 2 (mean 3, SD about 1.9 per draw).
  - Only teams that make an E4B/E2B entry one of their two final picks compete. That field is smaller than the 861 on the board, but unknown.
  - Rough odds (judgement, normal draws, winner likely near 8-9 of 58 private-equivalent):

| Our true mean | P(win) | Expected value |
|---|---|---|
| 3 (now) | under 1% | under $100 |
| 5 | about 5% | about $500 |
| 7 | about 20-30% | $2,000-3,000 |

- **Doing nothing new:** E4B entry stays k25 (#17), EV under $100.
- **E4B work is the only path with nonzero money EV,** and only if it raises the true mean by 2+ tasks, which nothing so far has done. With 15 days and 1 submission a day, there is room for about 3 E4B challengers at 3 draws each, or 5 at 2.

## 5. Levers the project has not tried

- **Grading by real tests** (headroom, RS selection, configs on non-public repos).
  - Never done. Every `episodes.jsonl` row carries `docker_image` and `FAIL_TO_PASS`.
- **An end-to-end eval on repos the model hasn't memorized.**
  - Agent configs are judged only on fastapi, rich, requests and httpx.
  - The 93 repo-disjoint holdout episodes (49 single-edit) come from obscure repos with Docker images. Turned into `run_eval.py` tasks, they would be the first local eval that could predict hidden tasks.
  - Untested; about 1-2 days to build (judgement). At about 3.5 min per task, one E4B arm on 93 tasks takes about 5.5 h on the 5060.
- **A deterministic localizer as an ADK skill script.**
  - AGENTS.md: submitted `.py` runs as skill scripts in the sandbox, and names must be kebab-case (the snake_case bug likely explains the forum's 0.00).
  - Idea: a script that ranks files by issue identifiers, traceback frames and `git grep` hit counts, and prints the top 5 with the best-matching `def`.
  - Target: the 40% wrong-file bucket, 69 of 80 of which never opened a gold file. Never tried.
  - Risk: E4B may not call it (k5's graph tools were called 3 times in 24 tasks on 31B). The prompt would have to make it the first call.
- **Localization headroom and RS on the search step.**
  - `build_edits.py` already emulates `git grep` byte for byte on 4,806 searches, and `fetch_repo.py` has sparse checkouts of 5,379 repos.
  - So multi-turn search-and-read rollouts can be simulated offline: grade "opened a gold file within k calls" and train on winning search trajectories.
  - This aims the fine-tune at the 40% bucket instead of the 32% one. Never tried.
- **E4B's unused budget.**
  - E4B submits at a median of 11 calls and 183 s, against 28 calls and 480 s.
  - 38-39 of 40 runs per arm called `submit_patch` voluntarily, and only 1 of 40 hit 8 min.
  - A second pass (for example "list the functions in the traceback or issue; is each one either changed or justified?") or a fresh-context reviewer after the fixer has never been tried. The k21/k22 trees put the extra agent before the fix, not after.
  - Cost: about 1 min per task. E4B has about 5 min spare.
- **Relabeling the 2,826 RS `edit_other` samples with tests.** It enlarges and de-biases the RS set at zero GPU cost (see 1).
- **Low value, noted so they aren't re-proposed:**
  - E4B `thinking_budget` doesn't bind: 6 of 236 samples reach 4,096 tokens.
  - E4B temperature 1.0 vs 0.2 is already covered implicitly: e4b-k11/k12 ran at 1.0 (6, 5 of 40), k25 at 0.2 (5, 6).
  - 12B with the modern prompt was never tried, but it isn't bonus-eligible and has no main-board prize path.
  - `{problem_description}` pinning matters little for E4B, which rarely reaches compaction in 11 calls.

## 6. Process gaps

- **Eval too small for its conclusions.** 59 holdout episodes, with wins on 8-10 tasks and 3 tasks carrying 60% of wins. A 2-sample difference was read as "flat". At least 200 episodes with per-task paired tests are needed, and real-test grading would help more than more samples.
- **Wrong success criterion fed into RS.** RS kept only AST-identical edits. So the training set is one-line, gold-identical fixes, which the base model already gets right (28% episode win rate on one-edit, 3-line tasks).
- **Off-distribution prefix.** Teacher notes stand in as the model's own earlier thoughts (380 vs about 3,500 chars), and the right file and lines are pre-read. The fine-tunes were trained and evaluated on that same artifact.
- **Temperature mismatch:**
  - RS sampled at 0.6, headroom and the harness run at 0.2.
  - Winners at 0.6 include lucky samples the model wouldn't produce at 0.2 (judgement: minor).
  - The 0.6 choice came from a 10-episode probe.
- **Holdout loss as a proxy:**
  - `rs-holdout.jsonl` is built from base's holdout headroom winners (20 rows, 8 episodes, 3 of them dominant). It isn't training leakage, but it measures "imitate base on 8 easy episodes".
  - The t6 run already showed holdout loss falling while headroom got worse.
- **Training the first edit only.** For E4B the first edit is not where most runs die (section 2). For 31B, "the first attempt decides" (50 of 53) is true, but 31B LoRA is a settled no-go, so the first-edit target has no model it clearly pays off on.
- **Agent configs ranked on memorized public repos, for both models.** k22 (E4B) gained +3.5 locally and lost 2 on hidden tasks. The project kept using `kaggle40` for E4B after that.
- **Nothing checks the episode distribution against hidden tasks.**
  - Hidden repos look Google-style (absltest, colocated `*_test.py`).
  - SWE-rebench episodes are generic GitHub repos, filtered to 1-3 files and at most 8 hunks. 16% are multi-file, against 4-file, 12-hunk gold patches on some winnable public tasks.

## Ranked gaps and next actions

1. **Fine-tuning targets the wrong failure (localization is 58% of E4B failures, first-edit quality 32%).**
   - Action: stop first-edit SFT/RS. Build localization headroom offline from the existing grep emulation and checkouts: from the task message, does E4B open a gold file within 6 calls? Then RS on winning search trajectories.
   - Cost: 1-2 days of code, plus local GPU nights.
   - Expected effect: unknown, but it is the only bucket big enough to move E4B by 2+ tasks.
   - Confidence that it is the right target: high. That it works: low to medium.
2. **No eval that predicts hidden tasks.**
   - Action: turn the 93 holdout SWE-rebench tasks into `run_eval.py` tasks graded in their Docker images, and use them for every E4B config A/B from now on.
   - Cost: 1-2 days, 60-180 GB of images, about 5.5 h of GPU per arm.
   - Expected effect: avoids the next k22 (a local gain that loses on hidden tasks).
   - Confidence: high that it beats kaggle40. Whether it tracks hidden scores is unknown until it is checked against #17 (4) and #18 (2).
3. **The headroom metric misgrades about 40% of edits.**
   - Action: test-based grading of headroom (35 single-edit episodes first) and relabeling of RS.
   - Cost: half a day of code, plus image pulls.
   - Expected effect: an honest read of rs-r16, which may be a gain (lenient estimate 28% to 34%). If it is, retrain on test-graded winners.
   - Confidence: medium.
4. **Deterministic localizer skill (kebab-case ADK skill script).**
   - Action: prototype it, check that it compiles and runs in the sandbox, A/B it on the eval from item 2.
   - Cost: 1 day.
   - Expected effect: aimed at the 69 of 80 wrong-file runs that never opened a gold file.
   - Confidence: low to medium (E4B tool uptake is poor).
5. **E4B leaves 60% of its clock unused.**
   - Action: a post-fix check step or reviewer, A/B'd on the eval from item 2.
   - Cost: half a day.
   - Expected effect: small, about +0.5-1 task (judgement).
   - Confidence: low.
6. **Submission allocation.**
   - Action: spend the remaining 15 slots on E4B challengers (3 draws each), not 31B prompt draws. 31B final pick = k13 family as is; second final pick = best E4B by mean.
   - Cost: none.
   - Expected effect: the only nonzero money EV (judgement: under $100 now; $500-3,000 if E4B's true mean reaches 5-7).
   - Confidence: medium on the allocation, low on winning.
