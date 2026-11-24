# Intel 2026-11-17: what others are doing, where the points are

Sources pulled into `research_notes/2026-11-17-finetune-review/intel/`:
- `topics/`, `topics_full.txt`: main forum, with full comment text.
- `paper_topics.txt`: paper-track forum.
- `lb/`: main leaderboard CSV, 2026-11-17 17:08 UTC.
- `smallboard/`: hosts' small-model board, updated 2026-11-15 23:55 UTC.
- `kernels/*.md`: notebook text.
- `ds/bhavesh/`: E4B controls dataset.

Topic ids are on kaggle.com/competitions/gemma-4-developer-agent/discussion/<id> unless marked "paper".

Labels used below:
- **V:** verified by me, from the data or from code.
- **C:** a claim by another team, not checked.
- **I:** my inference.

## 1. Leaderboard now

**Main board (V, `lb/`, 5,976 teams):**

| Score | Tasks of 58 | Teams | Cumulative rank | Median submissions |
|---|---|---|---|---|
| 0.29 | 17 | 1 (Yurnero, last submitted 10-29) | 1 | 18 |
| 0.24 | 14 | 14 | 15 | 28 |
| 0.22 | 13 | 110 | 125 | 20 |
| 0.20 | 12 | 536 | 661 | 16 |
| 0.18 | 11 | 1,146 | 1,807 | 11 |

- Median score 0.15. We are rank 539 at 0.20 with 20 submissions.
- **The ceiling has not moved since 10-29.** The 0.24 band grew from 11 teams (11-10) to 14, and 0.22 from 74 to 110. It follows submission counts, as before.
- Mobassir's best-of-k check (C, plausible) says that if every team had only resubmitted the Budget-Fit bundle (mean 10, sigma 1.53) as often as it actually submitted, about 1,730 teams would show 13+ tasks. The board shows 115. Only the 17-task team sits outside what luck explains. Source: notebook `mobassir/why-your-leaderboard-can-t-see-a-3-point-gain`.

**Small-model board (V, `smallboard/leaderboard.csv`, 1,103 teams, as of 11-15):**

| Score | Tasks of 58 | Teams |
|---|---|---|
| 0.12 | 7 | 2 (amunozo, Tergel Munkhbat) |
| 0.10 | 6 | 25 |
| 0.08 | 5 | 115 |
| 0.06 | 4 | 310 |
| 0.05 | 3 | 320 |

- We are rank 403 at 0.06. The top did not move in a week, while 0.10 grew from 18 teams to 25.

**Our 31B family draws:** k13 and k25 have drawn 11, 11, 10, 12, 11, 10, 8. Mean 10.4, level with the public recipe's 10.0.

## 2. Forum since 2026-11-12: what changed

**Host activity (V):**
- The only host posts are in 747519 (11-16 18:15 UTC): "looking into" the 11-09 stuck batch.
- About 15 submissions from 11-09 14:30-17:35 UTC stayed PENDING for 7-8 days and blocked their teams (one-pending limit). See 759630, 759162, 758953. Two had cleared by 11-17 (759322, 759162).
- Still unanswered by hosts:
  - 759388 (12 h rule at final scoring, scorer freeze, submissions after 11-25).
  - 759848 (is an SVD-derived LoRA allowed).
  - 759427, 759238, 759248 (training-data provenance).
- **Risk (I):** a stuck submission in the last week would block every later submission. Don't leave challengers to the final days.
- 11-25 is `kernelsPublishingDisabledDeadline` (759388). We upload `submission.zip` directly (V, `kaggle competitions submissions`), so this probably doesn't bind us. Still unconfirmed.

**No new top config.**
- No public bundle with a repeated mean above about 10-11.
- Reruns of public "0.22/0.24" bundles keep drawing 0.12-0.17 (C, several teams):
  - 757588: the 0.24 bundle drew 0.17.
  - 758969: Budget-Fit drew 0.17 then 0.12; Budget-Aware v2 drew 0.17 and 0.17.
  - lucifer19 notebook: the 0.24 recipe drew 0.12; bytes identical to their 0.13 bundle carry a "0.22" title elsewhere.
- 40 calls showed no gain: 0.15 (758969). The denpugovkin notebook's 40-call trial is unscored.

**Odd claim, 759514 (C):** a public notebook plus a zero LoRA, submitted 5 times, scored 0.15 every time. Another user says the same; a third saw 0.13-0.20.
- Possible reason: a deterministic config (temperature 0 or a fixed seed). I didn't check that notebook's sampling.
- Our own identical k25 zips drew 12, 10, 8, so the scorer is not caching results for us.

**Harness facts (C, consistent with ours):**
- Skill scripts run outside the agent sandbox. One team's BM25 skill indexed its own skill folder (758854 comment, 11-14).
- Non-kebab-case skill names score 0.00 (758854).
- The vLLM gemma4 parser loops forever on malformed arrays. The scorer's vLLM 0.19.1 lacks upstream fix PR #41991 (759580). Only relevant with array arguments, and we have none.
- vLLM's gemma4 parser splits string arguments at an inner `"` or backtick (vLLM issue 39069; paper 758545). Three prompt rules took dropped edits from 34 of 60 to 1, without saying anything about solves.

## 3. Fine-tuning reports from other teams

No team has reported a live adapter gain that held over 2 or more draws, on any model size. One unconfirmed claim (Mohammad Shadab Alam, 758968): a rank-8 LoRA "scores 0.17 more often than the base". No draw counts were given.

| Team / source | Model, data, method | Result | Failure mode |
|---|---|---|---|
| Nir Aberman, 758968 and 759329 | 31B, r8 LoRA, 442 "edit now" points from own solved runs | Offline edit rate 0-2% to 67%. Live 0.12 against base 0.15 and 0.13; a zero-weight adapter in the same slot also drew 0.12 | Training targets had no reasoning, so the adapter silenced thinking (0 of 109 calls had any) and tool calls leaked as text. A post-edit adapter repeated one test up to 144 times |
| Mobassir (notebook above) | 31B DPO LoRA (r16, on-policy pairs) | +2-3.5 points locally on hundreds of tasks. Live 9 and 9 against base 8 | Gain sat mostly on statements that restate the fix |
| Mobassir, section 6.2 | 31B, SFT on nvidia/Open-SWE-Traces | Teacher NLL fell 3x. Solves 37/60 to 11/60, then 4/51 | Thoughts were trimmed to 150 words (261 chars against base 829), so the agent copied one-line thoughts and 80% of calls repeated the previous one. A v2 with long thoughts landed level (51 against 53/120) |
| bhaveshmeghwal, dataset `did-the-agent-learn-e4b-controls` (V, read `table4_behaviour_seed61.json`) | E4B, Kimi-distilled LoRA | 13/128 to 6/128 | Median thought tokens 171 to 12; repeated calls 7% to 47%; empty patches 17 to 71. Their 4-arm zero-adapter test (8 tasks x 2 seeds) has base 1, zero adapter 3, trained 2: "NO_CONFIRMED_IMPROVEMENT" |
| shawnbaako, paper 758545 | E4B-class LoRA | 17/42 to 8/42 | Mask didn't supervise `<|tool_response>`, the token that ends a tool-call turn, so the model emitted up to 488 calls in one turn |
| so-nerdyy, paper 758081 | GRPO r16 | 15 against 16 on 76 held-out runs | Only about 10 training tasks were "sometimes solved", so too little signal |
| hamenoch, dataset `gemma-4-recovery-fine-tuning-runs-traces-logs` | 12B, SFT on own verified recoveries | Title: "Slower, Longer, Never Stopping" | Negative |
| sidhaarthshree, dataset `gemma4-e4b-edit-replay` (C) | E4B copy-LoRA | Exact `old_string` copies on "invented" moments 10.9% to 56.6% | Mechanics only. No solve-rate claim found |
| frankjcarmona, earlier (in AGENTS.md) | 31B, SFT/KTO/distillation | All flat | |

**Why our E4B SFT and RS didn't move (I, with the evidence):**
1. **Thought collapse.** The SFT result has the exact signature of Mobassir 6.2 and bhavesh:
   - Our `e4b-t6-r16` cut reasoning from 4,683 to 352 chars per sample and lowered holdout loss.
   - Three teams independently saw teacher-style or trimmed thoughts collapse deliberation.
   - Their cheap checks (reasoning length per call against base, share of calls identical to the previous one) would have flagged it before the headroom run.
   - RS on the model's own thoughts is the right direction in principle.
2. **Stop-token supervision is fine in ours (V).** The template renders a final assistant tool-call turn ending in `<|tool_response>`, and `render.py` and `render_rs.py` mask from the generation prompt to the end, so it is supervised. That rules out shawnbaako's failure.
3. **The real bottleneck is information, not first-edit skill.**
   - dominyellow (notebook `19-days-6-187-runs-0-18-a-win-i-couldn-t-submit`): on 47 hard tasks a hint ladder went 12 (none), 15 (general lesson), 21 (root cause, no names), 30 (file and function), 41 (gold diff).
   - 70% of the useful hints were maintainer decisions not in the issue.
   - In 17 of 96 tasks the tests import a new name the PR invented (3% solve rate against 31%). The model guessed it 3 of 17 times.
   - shawnbaako 758545: tasks whose statement is only a PR title solve 11%; adding the issue body gives 44%.
   - This matches our fifteenth round (7 of 18 never-solved tasks need unstated behaviour) and `firstedit.md` (27 of 73 wrong first attempts were tests wanting unstated behaviour).
   - Our `edit_ok` grader (same AST as a gold edit) rewards guessing those decisions, so 6-8% headroom on SWE-rebench holdout is largely a ceiling of the task, not of the model.
4. **The zero-adapter control is missing from our plan.** Two teams saw serving with `--enable-lora` itself move results (C): Nir's zero adapter drew 0.12 against 0.15/0.13; bhavesh's zero arm differed from base. Any E4B LoRA headroom or eval comparison needs a zero-adapter arm.

**SVD "correction" adapter (759848, C):** a team says a rank-128 LoRA derived from the SVD of E4B's own `per_layer_model_projection` tensor is "worth about 3 tasks" on their small-model entry. No training. They asked hosts whether it is allowed; no answer yet.
- **My check (V):** in the served w4a16-ct checkpoint `per_layer_model_projection` is int4-quantized (group 32, symmetric).
- Its error against the qat-q4_0-unquantized bf16 tensor is 6.68% relative. That is the same as an ordinary layer (layer 10 `down_proj`: 6.67%). So it isn't unusually damaged by quantization against that reference.
- What "correction" they mean is unclear: maybe against plain `gemma-4-E4B-it`, or a scale or serving bug.
- vLLM may not even apply LoRA to that module; our smoke adapter saw only the 258 decoder modules.
- Unverified. Watch 759848 for a host answer and details.

## 4. Public notebooks and datasets (last 7 days)

**Notebooks:**
- `denpugovkin/gemma-4-repair-lab-compare-before-you-submit` (126 votes): an incumbent "public 0.22" (Patchsmith V7 recipe, 8 min, 6 tools, 60 s commands). Its exp023/exp024 drew 0.12 each. Now trying 40 calls, unscored. Nothing new.
- `mobassir/...3-point-gain` (C, well documented):
  - It takes 18-37 draws per arm to separate a 1-task difference.
  - Thinking 2,048 kept solves level, cut timeouts 10 to 2 and ran 8% faster.
  - `include_thoughts: false` backfired, which matches our #13.
  - Compaction halves solve odds even after controlling for difficulty.
  - It needs a runtime margin of 1.36-1.4x over local projections.
- `dominyellow/19-days-...` (C): 30 variants paired against the best; none survived. 15 min / 50 calls and 8 min with 240 s commands timed out on the scorer for them. Their verdict is "information, not harness" (above).
- so-nerdyy (paper 758081): halving thinking was clearly worse, 20 against 29 on 64 paired runs. This conflicts with Mobassir, so thinking-budget effects are unsettled.
- 758969 (C), on E4B:
  - A "run the related test, fix, then submit" loop drew 0.08 and 0.05, against 0.05 for the sample agent.
  - Forcing no submit before 3 minutes drew 0.01.
  - Temperature 0.6, no graph tools, or long 31B-style prompts each drew 0.03.
  - The second agent in a zip with a different model (an E4B folder left in a 31B zip) made submissions fail with "Notebook Threw Exception".
- `lucifer19`, `victorzhong0110` packs, `ccuuuuy` "LB 0.22": repackaged public bundles. Nothing new.

**Datasets:** mostly paper-track artifacts.
- Useful if we keep training:
  - `harshpatel1692/sound-swe-tasks-small-agents`: 444 verified tasks, E2B/E4B runs, 13.8k graded fixes, SFT/DPO data. Writeup "Small Coding Agents Fail at the Edit, Not the Search".
  - `sidhaarthshree/gemma4-e4b-edit-replay`.
  - `chankhavu/gemma4-flash-sft-sample100`: DeepSeek V4.1 Flash teacher trajectories rendered for Gemma 31B, with thoughts.
  - `mobassir/swe-agent-eval-validity-gemma4`: 4,207 mined tasks plus a miner.
- None claims a leaderboard gain.

## 5. Strategy for the last 15 days

**Facts:**
- Each submission's private score is fixed, and it is independent of its public luck because the task halves are disjoint.
- The final private score is the better of the two picks.
- With one config at sigma about 1.5 tasks, two picks give mean + 0.85 tasks on average.
- (I) So which two k13-family submissions we pick doesn't matter in expectation. A higher public draw (#15) predicts nothing extra on private.

**Where we stand (I):**
- Our true mean is about 10.4 of 58, level with the field's recipe.
- On public, rank about 600 (top 10%, bronze range for 5,976 teams) needs 12 tasks.
- Most teams around us run the same recipe and also get best-of-two, so private bronze is roughly a coin flip for us.
- Each slot spent on something with a lower mean costs about 0.85 tasks of the best-of-two bonus.

**Small-model prize (I):**
- The winner will likely draw 7-9 private tasks: many teams, best-of-two, current top 7 public.
- Our E4B mean is about 3 (draws 4, 2). P(a draw of 8 or more) is well under 1%; even at a true mean of 5, about 5%, before beating the field.
- Expected value is about $50-300, against spending one main-track pick (about 0.85 tasks, a material share of bronze odds).
- Not worth a slot unless an E4B config shows a mean of 6 or more over 2 or more hidden draws, which no team has done.

**Challengers:**
- A challenger is worth a slot only if its true mean is at least the incumbent's.
- We can't measure that on the board (it needs 18+ draws). So challengers must be structurally different, cheap in runtime (31B notebook timing 285 s or less), and backed by paired local evidence on the winnable tasks.
- Everything others tried (rules, budgets, sub-agents, adapters) landed flat.

**Time cut-offs:**
- Merger deadline 11-25 (not relevant to us).
- Final 12-02 23:59 UTC = 12-03 05:29 IST.
- Queue waits of 12-41 h plus a stuck-batch risk mean the last submission likely to score should go in by about 11-30. Picks must be set manually; Kaggle's default (top two public scores) would choose #15 and a 0.18, which is fine anyway.

## 6. Ranked actions

1. **Stop E4B LoRA work aimed at points; keep it only as a paper-style study.**
   - Why: four independent teams plus our two attempts show no live gain; the headroom ceiling is information-limited; E4B can't win the bonus at mean 3.
   - Cost: none. Effect: frees 15 days.
   - Confidence: high.
2. **Fix the final picks now: two 31B k13-family submissions (for example #15 58174098 and #16 58213672), never an E4B one.**
   - Why: picks are fixed draws; the best-of-two bonus is about +0.85 tasks; E4B forfeits it for a prize with odds under 1%.
   - Cost: none. Effect: about +0.85 private tasks against using a slot on E4B.
   - Confidence: high.
3. **If one more challenger is tried, make it a single structural change aimed at the information gap, timed on 31B.**
   - What: for example, an explicit "find and state the exact new behaviour or names the tests will need; grep existing tests for analogous assertions before editing" step, or a test-feedback loop.
   - Cost: about 7 GPU quota hours for a 40-task run plus 1 submission.
   - Effect: maybe +0-1 task. Confidence: low.
   - Submit by about 11-28 so a stuck queue can't block it.
4. **If RS training continues anyway, add the three-team checks before any eval.**
   - What: reasoning chars per call against base (within about 30%); share of calls identical to the previous one (under 10%); a zero-weight-adapter arm in every headroom or agent comparison; then a 40-task local agent run against base and zero adapter.
   - Cost: hours. Effect: stops false positives.
   - Confidence: high that the checks are needed.
5. **Watch 759848 (SVD adapter ruling and details) and 759388 (12 h and final-scoring rules).**
   - What: if the SVD correction is real and allowed, it is a free, training-free E4B gain to replicate. But E4B is still not worth a pick (item 2).
   - Cost: minutes per day. Confidence: low that it matters for us.
6. **Don't raise budgets (calls, minutes, command timeout).**
   - Why: 15 min / 50 calls and 8 min / 240 s timed out for dominyellow; 40 calls / 8 min ran past 12 h for others; no team saw a gain from more calls.
   - Confidence: medium-high.
