# Luck and eight minutes lifted #7

*Written 2026-10-27 from four research notes plus the 10-24/10-25 research. "Tasks" means public-LB tasks out of 58.*

**Maintainer decisions after this report (2026-10-27):**
- **We don't submit Budget-Fit's (or any team's) files unchanged.** Pathway #1 and the "#8 = Budget-Fit" step are dropped; its ideas go into our own configs (C1 onward).
- **Kaggle shows no runtime** on the Submissions page either, so #7's run time stays unknown.
- **The 1.6-1.8x slowdown stays as one reason the cap binds.** The framing: 8 min solves more of the harder hidden tasks, not just that 6 min lost time.

- **#7's 0.15 (9 tasks) is about half real and half luck.**
- **8 min probably adds about 1 task.** Best estimate **+0.8** (90% range −0.4 to +2.0).
- With no cap effect at all, a 9 still had a **24-33% chance**.
- **0.12 → 0.13 was pure noise.** #6's extra prompt section changed nothing.
- Our true mean at 8 min is **about 8.5**, still **about 1.5 below Budget-Fit's 10.0**.
- **Worst testing flaws:** public tasks hide time-cap effects, and single runs hide anything under ~5 of 25.
- **No single lever has evidence for +3 tasks.** A full stack might give about +2.
- **Best bets:** reach Budget-Fit's level (+1 to +1.5), then test committing to an edit earlier (+0.5 to +2.5, uncertain).
- **Today:** submit a draw (nothing is pending), read #7's runtime, start the kernel fix.
- **Before 10-31:** spend the expiring **7.7 GPU h** on one paired test.

## Eight minutes bought about one task, and luck added the rest

### Three draws, one real comparison

| Sub | Files | Cap | Score | Tasks |
|---|---|---|---|---|
| #5 | k2 | 6 min | 0.12 | 7 |
| #6 | k2 plus the inert "Thinking" section | 6 min | 0.13 | 8 |
| #7 | k2 | 8 min | **0.15** | **9** |

- Identical files vary by **about 1.56 tasks per draw** (SD) ([draws dataset][draws]).
- #6's section left thought length unchanged (902 vs 923 chars per call) ([AGENTS.md][agents]).
- So **#5 and #6 are two draws of one agent.**
- Only **8 → 9** tests anything, and one draw can't show a change under about 3 tasks.

### How big the 8-minute effect is

| Prior used | Effect | P(8 min helps) | 90% range |
|---|---|---|---|
| None (data alone) | +1.5 | 0.78 | −1.6 to +4.6 |
| Skeptical, N(0, 1) | +0.3 | 0.64 | −1.1 to +1.8 |
| From our traces, N(0.7, 0.8) | **+0.8** | **0.87** | −0.4 to +2.0 |

- Method: a Bayesian update on 9 against a 7.5 mean, SE about 1.9 ([time-cap note][tc]).
- The gap to Budget-Fit falls **from 2.5 to about 1.45 ± 1.1 tasks** (P(gap > 0) about 0.91).
- Proving +1.5 against 0 needs **10-17 draws per arm**. Not worth the slots.

### What 8 minutes buys, from our traces
- At 6 min, **36 of 140 task-runs (26%) hit the clock** ([time-cap note][tc]).
- **21 of those 36 had no library edit yet.** 12 of the 21 were stuck reproducing.
- At 8 min the **28-call cap binds instead.** In lb024, 15-17 of 25 tasks ended on calls and 2 on the clock ([failure note][fa]).
- On public tasks, minutes 6-8 added **no new solve** (0, against about 1.8 expected).
- So any gain has to come from **harder hidden tasks that are still searching at minute 6** (inference).
- Outside sweeps are mixed. One gained +9/129 going from 6 to 10 min; a calibrated sweep went 43/47/43 ([746250][f746250], [747857][f747857]).

### Reconciled: the audit's z ≈ 0.8 against the time-cap note's P ≈ 0.85
- Both notes use the same data: 9 against a 7.5 mean, SE about 1.9.
- **The audit's z ≈ 0.8 is the data alone** (P that it helps about 0.78).
- **The time-cap note's P ≈ 0.85 adds a prior** built from our own traces.
- They don't conflict. They answer different questions.
- **Verdict:** unproven, likely about +1. Keep 8 min: it can't cost solves and it fits in 12 h.

### Reconciled: hidden tasks are harder, not 1.6-1.8x slower
- At 1.6x, 8 min / 28 calls would take **about 15 h** and fail every draw ([time-cap note][tc]).
- Yet such configs finished **at least 11 times**: Budget-Fit 10 times, plus our #7 ([draws dataset][draws]).
- **The largest slowdown that fits in 12 h is about 1.05x** (1.23x with light overheads).
- The 1.6-1.8x figure came from **one team's 5 min / 70-call agent** ([speed.md][speed]).
  - It was timed from submission to completion, with queue and validation time unknown.
- That author's own range is **1.5-5x**, too loose to use.
- Hidden tasks are **about 3x harder** (42% of public tasks solved against about 13-16% of hidden ones), but not slower.
- **Still to fix:** AGENTS.md and the `eval_config.yaml` comment still cite 1.6-1.8x (not edited here).

### 12 h headroom per config (modelled at public-task pace)

| Cap / calls | Hours for 120 tasks | Overrun risk per draw |
|---|---|---|
| 6 / 28 | 10.7 | very low |
| **8 / 28 (#7)** | **11.7** | **about 1-2%** |
| 9 / 28 | 12.0 | about 10% |
| 10 / 28 | 12.3 | about 25% |
| 8 / 32 | 12.2 | about 20% |
| 8 / 36 | 12.7 | about 55% |
| 12 / 28 | 12.8 | about 60% |

- Assumes 600 s of vLLM startup and 35 s of setup per task ([time-cap note][tc]).
- Configs that finish imply the hidden pace is at or below the public pace, so real hours are likely lower.
- An overrun loses the whole run and the day's slot ([752017][f752017]).
- **The API doesn't report #7's real runtime.** The Submissions page appears to show it ([submissions][subs]).

## Our tests can't see what moves the leaderboard

### Flaw register, worst first

| # | Flaw | What it misled | Fix |
|---|---|---|---|
| 1 | **Public tasks are familiar and easier**, so longer caps show no gain on them | 6 min kept for #5 and #6 | Decide time and budget levers on LB draws |
| 2 | **One run per arm.** Run SD is 1.67 on kaggle25, so Δ < 5 is noise | k4 "call plan load-bearing", k7 → #6, "past the noise floor" | 2 or more paired runs per arm; per-task tests |
| 3 | **The notebook sandbox isn't the scorer's** (see below) | Agent feedback; the value of test steps | Kernel parity fix and a per-task import check |
| 4 | **kaggle25 was chosen on k1's outcome** | k2's drop in waste was credited to the prompt (k3 matched it) | Never compare against the run used to select |
| 5 | **11 rounds tuned on the same 25 tasks** | Local gains overstated | Freeze a holdout from the 64 never-run tasks |
| 6 | **Proxies with no within-task link** (stray files, SyntaxErrors) | k10 judged on leak counts while empty patches rose 3 → 7 | Track empty patches, first-edit call, timeouts without an edit |
| 7 | **Two familiar repos, no colocated tests** | Search changes under-valued | Stratify by repo; treat search as an LB question |
| 8 | "Agent s" includes setup (2.5-40 s depending on the day) | Small 12 h errors | Report trace-span agent time |
| 9 | **E4B as a stand-in** | v5 prompt adopted on a +2 on E4B | Use E4B for format and smoke checks only |
| 10 | Grader flakiness unmeasured; kernel allows 3,600 s startup against the scorer's 1,200 s | Nothing yet | Regrade one run 3 times; log startup against 1,200 s |

Source: [audit note][audit].

- **Regression to the mean:** on the 10 tasks k1 solved, later runs average **6.7**. On the 15 it failed, they average **2.2** ([audit note][audit]).
- **11 of 25 kaggle25 tasks were never solved** in 11 runs. They take about 40% of runtime and carry no information.
- For 80% power on 24 tasks you need **11 runs per arm for Δ 2, or 5 for Δ 3** ([audit note][audit]).

### Reconciled: how broken the notebook test environment is
- **Cause:** a subprocess sandbox that sees the host's site-packages, with `PYTHONPATH` set to the workspace root only ([subprocess.py][sb], [kernel][kernel]).
- **Flat-layout repos** (fastapi, rich, httpx) import the **edited copy**.
- **Src-layout `requests`** imports the **copy installed in the image** ([k2 requests_7315 trace][t7315]).
- Dependencies (pydantic, starlette) come from the image, not from the grader's pinned versions.
- `dirty_equals` and `inline_snapshot` are missing, so some fastapi tests fail at collection.
- The notebook runs Python 3.12.13; the scorer runs 3.13.
- A forum user found the same thing independently ([752672][f752672]).

| Evidence from notebook runs | Valid? | Why |
|---|---|---|
| Solve counts | **Yes** | Regraded in our Docker grader; 0 of 282 patches passed on Kaggle and failed locally |
| Agent's own checks on requests | **No** | Its repro and tests ran the old code |
| Agent's fastapi test runs | Partly | Wrong dependency versions; missing test deps |
| Per-task timing | Mostly | Generation is about 98% of agent time and tools 1.1-1.3%, but tests failed fast |
| 12 h safety at 8 min | **Yes** | Rests on scorer finishes, not notebook timing |
| Value of repro, verify and test steps | **No** | Feedback was sometimes false; pytest ran only 0.3-0.6 times per task |

- **Verdict:** "broken" is right for the agent's own verify loop and for test cost.
- It is wrong for solve counts and for 12 h safety.
- The hosts haven't confirmed the scorer's backend. The harness README says Docker is the default ([752490][f752490]).

### Earlier conclusions this overturns

| Earlier claim (10-25 docs) | Now |
|---|---|
| "6-min cap is right" (hidden tasks 1.6-1.8x slower) | Wrong premise; 8 min drew our best |
| Scratch files are "the main lever, +1-3" | No within-task link (6 tasks each way) |
| Temperature and 6 min are "past the noise floor" | Single runs; can't be detected either way |
| "The call plan is load-bearing" (k4: 7 vs 10) | P about 0.14 under noise; unproven |
| Gap to Budget-Fit is 2.5 tasks, z about 2.1 | About 1-1.5 tasks after #7 |

Sources: [improvements doc][imp], [top-teams doc][top], [audit note][audit].

### What our testing got right
- **Rejected k9** (thinking_budget 1,024): it lost 3 near-always tasks and broke 25 edit calls.
- **Rejected k8** (40 calls): clock cuts rose from 9 to 15.
- **Rejected k6b** (sub-agent): it cost a measured +55 s per task.
- **Regraded locally:** Kaggle's sandbox halves solve counts.

## Half our losses found the bug but never edited

| Loss bucket (96 unsolved core runs) | Runs | Lever |
|---|---|---|
| **Empty patch** | **47** | Commit earlier, cap repro |
| Right file, wrong fix | 20 | Nothing we tested worked |
| Partial multi-file fix | 12 | Parallel-implementation rule (small) |
| Wrong file | 11 | Localization |
| Broken code or escapes | 4 | Edit guards |
| Broke passing tests | 2 | "Keep behaviour the issue doesn't mention" |

Source: [failure note][fa].

- **43 of the 47 empty runs had read a gold file.** They found the code and never committed to an edit.
- **First edit by call 12: 39/52 solved.** Later: 30/68. Never: **0/45**.
- Within the same task, solved runs edited earlier in **12 of 13** flip tasks ([audit note][audit]).
- Budget-Fit on 112 tasks shows the same: an edit by call 12 solved 31/47, after call 20 only 4/17 ([749198][f749198]).
- Losing runs ignore the call plan: **median first edit at call 19.**
- **Repro takes 31% of agent time** in k2-like runs, and 27% even in lb024.
- Clock-ended empty runs think **twice as much per call** (569 vs 281 tokens).
- About **5 of the 11 never-solved tasks can't be solved from the text** (a title plus a link).
- Link-only issues: **11% solved**, against 48% for the rest.

## No lever is worth three tasks on its own

### Pathways, ranked

| # | Pathway | Gain vs #7 (of 58) | Confidence | Cost to test | 12 h risk |
|---|---|---|---|---|---|
| 1 | **Budget-Fit's exact files** as a floor and a final-pick candidate | **+1 to +1.5** | Medium-high | 2-3 draws, 0 GPU | Low (scored 10 times) |
| 2 | **Drop the mandatory repro step** (plus `git grep`, "search only /workspace", unittest fallback) | +0.5 to +1.5 (overlaps #1) | Low-medium | ~6 GPU h, 5-6 draws | Lowers it |
| 3 | **Commit-early package:** best-guess edit before any repro, at most one short repro, a read cap | +0.5 to +2.5 (central +1.2) | Low | ~17 GPU h, 5-6 draws | Lowers it |
| 4 | **Reinvest saved time:** 8 min / 32 calls | +0.5 to +1.5 on top of #3 | Low | Timing replay, 2-4 draws | ~20% unless #3 saves 30-40 s per task |
| 5 | **Final picks by mean:** two submissions of the best config | +0.5 to +1 (private) | Medium-high | None | None |
| 6 | Edit guards: malformed calls, escapes, heredoc fallback | 0 to +0.7 | Medium (on counts) | In a bundle | None |
| 7 | Hidden-repo hygiene: colocated `*_test.py`, unittest, link-only issues | 0 to +1 | Low | In a bundle | Low |
| 8 | 9 min / 28 calls | 0 to +0.4 | Low | 2-4 draws | ~10% |

Sources: [failure note][fa], [external note][ext], [time-cap note][tc].

- **#1 is the only gain over 1 task with real evidence:** 10 draws, mean 10.0 ([draws dataset][draws]).
- **#2 targets our main structural outlier.** No multi-draw public config forces a repro ([external note][ext]).
- **#3 attacks half our losses**, but prompts move Gemma's pacing poorly.
- **Stacking #1-#4 (they overlap): about +1.5 to +3, central about +2.**

### Why no +3 lever exists
- **Stronger models gain only 4-5 of 124 tasks in this harness** (Qwen3.6-27B 59, Gemma 54) ([747168][f747168]).
- **No public config averages above about 10.** The 0.24s are best-of-n luck ([top-teams doc][top]).
- A screen on fresh repos **ties the two main prompt families** at 9/31 ([Gluzdov][gluz]).
- **64 of 114 public tasks were solved by no config** in 692 runs ([Provorov][provorov]).
- Prompts can't shorten Gemma's thinking (k7) or reliably move its first edit earlier.

### Not levers: skip these
- **Temperature 0.2:** tied in every test (0 ± 1).
- **Thinking off:** lost **48 → 23** on 129 tasks ([752671][f752671]).
- **thinking_budget 1,024:** lost 3 near-always tasks (k9).
- **Sub-agents:** 5/19 against 8/19, and +55 s per task (k6b).
- **LoRA:** no team reports a gain ([752797][f752797]).
- **10+ min, or 36+ calls:** 25-60% overrun risk.
- **An E4B pick for the small-model bonus:** it costs the second 31B pick ([751104][f751104]).
  - E4B solved 1/25 locally, and the small-model top is 0.10 ([small-model board][small]).

## Lock in the 10-task floor, then test committing earlier

### Resources left

| Resource | Amount |
|---|---|
| Scored draws by 12-02 | **About 20-25** (1 per day, 1 pending, 14-33 h queues) |
| GPU quota now | **7.7 h, expires 2026-10-31 00:00 UTC** |
| GPU quota after that | 30 h/week; about 120 h usable before the freeze |
| One 25-task 8-min run | About 2.4 h wall ≈ 5 quota h; at most 2 at once |
| Pending submissions | **None**, so today's slot is free |

Sources: `kaggle quota` and `kaggle competitions submissions`, read 2026-10-27; [AGENTS.md][agents].

### This week (10-27 → 10-30)
- **10-27:** submit **#8 = Budget-Fit V5's exact files** ([Budget-Fit][bf]).
- Validate it first, and zip with no directory entries.
- **10-27:** read **#7's displayed runtime** on the Submissions page ([submissions][subs]) and log it.
- **10-27:** correct the 1.6-1.8x lines in AGENTS.md and `eval_config.yaml`.
- **10-28:** build **C1 = #7 without the mandatory repro step and its rerun** (one change).
- **10-28:** write the **kernel parity fix**: no host site-packages, test deps installed, log each task's `pkg.__file__`.
- Validate it with **gold and empty patch controls** before any agent run.
- **10-29/30 (~6.5 GPU h):** run #7 and C1 **at the same time** on about 16 tasks (13 flip tasks plus 3 sentinels).
- Judge it on **empty patches, first-edit call, timeouts without an edit, and agent seconds per task.** Not on solves.
- If the kernel fix slips, run on the old kernel and ignore the requests tasks.
- **When #8 scores:** submit **#9 = #7's files** (the second 8-min draw).

### Weeks after the quota reset

| Week | GPU (30 h/week) | Draws |
|---|---|---|
| 10-31 → 11-06 | Pool run on about 45 never-run tasks (~8 h); A/B of C1 vs C2, 2 runs per arm (~17 h) | C1 ×2 if the screen looks good, Budget-Fit ×1, #7 ×1 |
| 11-07 → 11-20 | About 3 paired A/Bs: commit-early variants, edit guards, hygiene; reinvest time only if time was saved | About 8-10, leader against challenger |
| 11-21 → 11-27 | Last new config by 11-24; holdout check of the top two (~8 h) | About 5, top two only |
| 11-28 → 12-02 | None | 2-4 of the top config, then pick |

- **C2** = the better of C1 and #7, plus the commit-early package and edit guards.
- **11-25** is the entry and team-merger deadline.

### Draw budget

| Config | Role | Draws |
|---|---|---|
| Budget-Fit V5, exact files | Known-mean floor | 2-3 |
| #7 files | Incumbent (1 done) | 2-3 in total |
| C1: #7 without the repro step | Tests our main outlier | 5-6 |
| C2: C1 plus commit-early | Upside | 5-6 |
| Reserve | Top config, final week | 3-4 |

### Rules to write down before each run
- **Adopt** if the summed per-task Δ is ≥ +4 over 2 × 26 task-runs and a sign test agrees.
- **Or adopt** if Δ ≥ +2 and the linked readouts move as predicted.
- **Kill** a change that loses 2 or more sentinel tasks.
- **Otherwise** record "no evidence", not "no effect".
- **On the LB:** drop a config that trails the leader by more than 2 after 3 draws.
- **12 h guard:** agent seconds per task at most about 5% above #7's on paired tasks.
- **Don't raise the cap or the call count** without a measured runtime margin of 1 h or more.
- **One change per submitted config.** Log each zip's hash.

### Final picks
- **Select both picks by hand.** Don't rely on automatic selection.
- Rank configs by **mean over 5 or more draws**, shrunk toward the pooled mean.
- Default: **two submissions of the best config** (about +0.9 private tasks over one) ([752220][f752220], [top-teams doc][top]).

### What would change the plan
- If #7's runtime is ≤ 11.0 h, 9 min carries only about 2-5% risk, but it's still worth only about +0.3.
- If the C1 screen leaves empty patches and first-edit call unchanged, the repro step isn't the gap. Build C2 on Budget-Fit instead.
- If Budget-Fit draws ≤ 8 twice, suspect scorer drift before comparing anything.
- If C2 can't get the first edit to call 12 or earlier, or empty patches to 4/25 or fewer, the remaining upside is mostly picking by mean.

### Realistic outcome
- **Floor: a mean of about 10 of 58 (0.17)** once Budget-Fit or C1 confirms.
- **Upside: about 11-12 (0.18-0.20)** if committing earlier works.
- The best public draw will flatter that by **about 2 tasks** (best of 5-6 draws).

## Conclusion
- **The 8-minute fix was catching up, not pulling ahead.** Every multi-draw public config already used it.
- What still separates us from Budget-Fit is **something we add (the forced repro step), not something we lack.**
- Our biggest loss bucket is **a pacing habit Gemma resists.** Judge fixes by first-edit call and empty patches.
- **Local runs measure behaviour. Only the leaderboard can judge** time, budget and hard-task effects.

## Sources

[agents]: ../AGENTS.md
[tc]: ../research_notes/Pit%20crew%20gains%20flaws%20and%20pathways/score_signal_and_time_cap.md
[audit]: ../research_notes/Pit%20crew%20gains%20flaws%20and%20pathways/testing_methodology_audit.md
[fa]: ../research_notes/Pit%20crew%20gains%20flaws%20and%20pathways/failure_anatomy_and_levers.md
[ext]: ../research_notes/Pit%20crew%20gains%20flaws%20and%20pathways/external_intel_since_oct25.md
[top]: ../docs/research-2026-10-25-top-teams-and-model-class.md
[imp]: ../docs/research-2026-10-25-gemma4-competition-and-improvements.html
[sb]: ../.venv/lib/python3.12/site-packages/swegemma/sandbox/subprocess.py
[kernel]: ../scripts/kaggle_eval_kernel.py
[t7315]: ../results/kaggle-k2/results/traces/trace_requests_7315.json
[subs]: https://www.kaggle.com/competitions/gemma-4-developer-agent/submissions
[draws]: https://www.kaggle.com/datasets/dariushafshar/gemma-4-agent-public-config-draws
[speed]: https://github.com/rodriguescarson/gemma-swe-agent/blob/wip/gemma-agent/research/speed.md
[bf]: https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent
[gluz]: https://www.kaggle.com/code/dmitriigluzdov/gemma-4-public-agent-ideas-and-evidence
[provorov]: https://www.kaggle.com/code/leoprovorov/single-agent-anytime-patch
[small]: https://www.kaggle.com/code/ryanholbrook/gemma-4-developer-agent-small-model-leaderboard
[f746250]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250
[f747857]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747857
[f747168]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168
[f749198]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749198
[f751104]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751104
[f752017]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752017
[f752220]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752220
[f752490]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752490
[f752671]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752671
[f752672]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752672
[f752797]: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/752797

- Research notes (2026-10-27): [time cap and score signal][tc], [testing audit][audit], [failure anatomy][fa], [external intel][ext].
- Earlier research: [top teams and model class][top], [competition and improvements][imp].
- Project record: [AGENTS.md][agents]; traces and grades under `../results/`.
- Kaggle: [submissions][subs], [config draws dataset][draws], [Budget-Fit][bf], [Gluzdov][gluz], [Provorov][provorov], [small-model board][small].
- Forum: [746250][f746250], [747168][f747168], [747857][f747857], [749198][f749198], [751104][f751104], [752017][f752017], [752220][f752220], [752490][f752490], [752671][f752671], [752672][f752672], [752797][f752797].
- Other: [rodriguescarson speed.md][speed]; harness code [subprocess.py][sb], [kaggle_eval_kernel.py][kernel].
