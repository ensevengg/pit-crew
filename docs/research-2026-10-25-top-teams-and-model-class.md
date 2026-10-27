# How the 0.22-0.24 teams get there, and how Gemma 4 31B compares to its size class

Research notes, 2026-10-25. Sources: the public leaderboard (downloaded 2026-10-25 14:52 UTC, 3,739 teams), 37 forum threads, 17 public notebooks, the public config-draws dataset, model cards and benchmark leaderboards. Links are at the end. The `.html` twin shows the main chart.

## Short version

- **The 0.22-0.24 teams run the same public recipe as everyone else and submit more often.** No public evidence shows a config that averages above about 10 of 58 tasks (0.17).
- **Identical files score anywhere in a 3-6 task range.** The public config with the most draws (Budget-Fit) averages 10.0 of 58 over 10 draws. Budget-Aware v2 drew 13 (0.22) on its first run, then averaged 8.7 over its next 7.
- **Our two draws (7 and 8) average 7.5, about 2.5 tasks below Budget-Fit.** That gap is about 2 standard errors, so our files are probably worse on the hidden tasks. The clearest difference is our 6-minute cap: every public config with a well-measured mean uses 8.
- **On standard benchmarks Gemma 4 31B trails the best model its size by about 25 points:** SWE-bench Verified 52.0 against 77.2 for Qwen3.6-27B, both measured in Qwen's scaffold. In this competition's harness the gap shrinks to about 4 points (59 vs 54 of 124 public tasks). The harness, not the model, sets the ceiling.

## 1. The leaderboard is a staircase of whole tasks

The public score is tasks solved out of 58, truncated to two decimals. 58 is the only count near 60 that reproduces every displayed score, and truncation explains 0.12 = 7 and 0.13 = 8 (Dariush Afshar's analysis; our own scores fit it).

| Score | Tasks of 58 | Teams | Median submissions per team |
|---|---|---|---|
| 0.24 | 14 | 4 | 17 |
| 0.22 | 13 | 39 | 14 |
| 0.20 | 12 | 183 | 12 |
| 0.18 | 11 | 504 | 10 |
| 0.17 | 10 | 621 | 7 |
| 0.15 | 9 | 529 | 5 |
| 0.13 | 8 | 388 | 4 |
| 0.12 | 7 | 309 | 3 |

- The median team scores 0.15 (9 tasks). We are rank 2,268 at 0.13, with 6 submissions (4 scored).
- Best score rises steadily with submission count. The board shows each team's best draw, and a best-of-n draw overstates a config's mean by about 0.9 tasks for 2 draws, 1.8 for 5, 2.4 for 10 and 2.9 for 20 (normal model, per-draw SD 1.56).

## 2. Same files, different scores

The public config-draws dataset traces each scored public notebook version to the exact files it submits (by hash). Every file set scored more than once:

| File set | Draws (tasks of 58, oldest first) | Mean |
|---|---|---|
| Budget-Fit Single Agent V5 (verracodeguacas) | 10 10 11 9 11 10 11 8 11 9 | 10.0 |
| SuperAgent V8 (Matterhorn3838) | 8 11 8 12 | 9.75 |
| "Baseline LB 0.24" V2 (Hanh Tran) | 8 11 9 | 9.33 |
| Budget-Aware Coding Agent v2 V10 (Igor Zharov / flexonafft) | 7 9 13 10 8 7 10 10 | 9.25 |
| "Baseline LB 0.24" V4 (Hanh Tran) | 9 8 | 8.5 |
| Patchsmith V1 | 5 6 | 5.5 |
| **Ours: k2 (#5) and k7 (#6), near-identical files** | **7 8** | **7.5** |

- **One draw moves by about 1.4-1.8 tasks (SD), pooled across file sets.** That is about 0.56 of a binomial draw, because tasks differ in how often they are solved. 95% of draws land within about ±3 tasks of the config's mean.
- **The 0.24 in "Baseline LB 0.24" is one draw.** Its three identical draws average 9.33. Budget-Aware v2's headline 0.22 was its luckiest of 8.
- **Telling two configs apart needs many draws:** about 40 per config for a 1-task difference, 11 for 2 tasks, 6 for 3 (two-sided t-test, 80% power).

## 3. Can noise alone produce the top of the board?

We simulated the board. Each of the 1,351 teams with 10 or more tasks runs one config with mean μ and per-draw SD σ, scores 60-80% of its submissions (the rest fail), and shows its best draw.

| Config mean μ (tasks) | Expected teams at 14+ | Observed |
|---|---|---|
| 9.5 | 21-124 | 4 |
| 10.0 | 56-234 | 4 |
| 10.5 | 136-395 | 4 |

- If every team ran a config averaging 10 tasks, noise would put dozens to hundreds of teams at 0.24 or higher. Only 4 are there.
- So the top of the board needs no config better than the public ones. Most teams' configs average below 10, and the 0.24s are lucky draws among about 3,700 teams.
- A team at 14 with about 12 scored draws most likely has a config averaging about 10-11.5 tasks (0.17-0.19). That is level with Budget-Fit, or a task above it.
- Dariush Afshar reads it more cautiously: best-of-n alone explains only about 0.65 tasks of the 4-task gap between the 0.17 and 0.24 blocks. Under both readings, no single config has been shown to average above 10-11.

## 4. What the top public configs have in common

Of the 13 public notebooks whose settings we could read, 11 use exactly the recipe below. One uses 7 minutes, and one uses 4 minutes with a sub-agent:

| Setting | Budget-Fit lineage | Ours (k2/k7) |
|---|---|---|
| Model | 31B | 31B |
| Agents | 1, no sub-agents, no skills | 1 |
| Temperature | 0.2, top_p 0.95 | 1.0, top_p 0.95, top_k 64 |
| Thinking | 4,096, `include_thoughts: true` | same |
| `max_output_tokens` | 8,192 | 8,192 |
| Time / calls / command timeout | **8 min** / 28 / 240 s | **6 min** / 28 / 240 s |
| Tools | starter set incl. `write_file` and graph tools (graph banned in prompt) | no `write_file`, no graph tools |
| Prompt | find, edit, run one targeted test, submit. Edit by call 12, nothing new after call 20 | the same call plan, plus a **reproduce step** before the fix and a repro rerun after it |

What the top configs leave out, and what the forum found when people tried it:

- **LoRA:** no team has reported a gain over its own prompt-only baseline (threads 748051, 750961, 750713, 751596). One commenter claims the top submissions use no fine-tuning. Others say both the published 0.22 and 0.24 baselines used none.
- **Sub-agents and skills:** no gain, and they cost time. One analyzer study gained 1 task in 129. A skill submission scored 0.00.
- **Graph tools:** semantic search returned nothing on all 21 calls in one 129-task study, and no graph call found the gold file before the first edit.
- **Thinking off:** 23/129 against 48-51 with thinking on. Hiding thought summaries cost 16 tasks (51 to 35).
- **Temperature:** 0.0, 0.2, 0.4 and 1.0 all land within about 3 tasks of each other in every test, including our k3.

## 5. Why our files probably score lower, and what to test

- **The gap:** 7.5 against Budget-Fit's 10.0. With a pooled SD of 1.56, the standard error of the gap is 1.2, so z is about 2.1 (two-sided p about 0.04). With Budget-Fit's own tighter spread (SD 1.05), z is about 3. A third draw of our files would settle it.
- **Our local A/B can't see it:** on public tasks k2 (6 min) solved 10/25 and the lb024 files (8 min) solved 9/25.
- **The likeliest cause is the 6-minute cap.**
  - One team's write-up found hidden tasks take 1.6-1.8x as long as public ones, so a cap that rarely binds locally binds more on the scorer. k2 already hit 6 minutes on 9 of 25 public tasks.
  - Budget-Fit's author chose 8 minutes because only about half the fixes Gemma eventually finds are in the file after 4 minutes.
  - The evidence on time is mixed, though. One 129-task sweep on fast GPUs gained 9 tasks going from 6 to 10 minutes, but a calibrated 4 / 4.5 / 7 minute sweep (about 5 / 5.65 / 8.8 Kaggle minutes) gave 43 / 47 / 43.
- **Second candidate: the reproduce step.** Budget-Fit has none. Ours writes and reruns a repro script, which costs calls and time and produced 21 SyntaxErrors in 50 tasks (k2, k7).
- **Temperature is an unlikely cause:** it tied in every test.
- **The 12 h risk at 8 minutes:** Budget-Fit's files at 8 minutes scored in at least 10 public draws. Our own 8-minute failures (#3, #4) were on the scorer's side, as the hosts confirmed. On the other hand, the Budget-Aware files on 12B at 8 minutes ran past 12 h, and one team's Budget-Fit zip errored twice. lb024 (8 min) took 319 s per task on our public tasks, about 10.6 h for 120 tasks.

## 6. Gemma 4 31B against its size class

### Standard benchmarks (each vendor's own scaffold, about 200k context)

| Model | Size | SWE-bench Verified | SWE-bench Pro | Terminal-Bench 2.0 | LiveCodeBench v6 |
|---|---|---|---|---|---|
| Gemma 4 31B | 30.7B dense | 52.0 | 35.7 | 42.9 | 80.0 |
| Qwen3.6-27B | 27B dense | 77.2 (70.0 in vals.ai's mini-SWE-agent) | 53.5 | 59.3 | 83.9 |
| Qwen3.5-27B | 27B dense | 75.0 | 51.2 | 41.6 | 80.7 |
| Qwen3.6-35B-A3B | 35B MoE, 3B active | 73.4 | 49.5 | 51.5 | 80.4 |
| Devstral Small 2 | 24B dense | 68.0 (Mistral) | - | - | - |

- The Gemma 4 31B column comes from Qwen's model card, which ran it in Qwen's scaffold. Google's own card has no SWE-bench numbers, only LiveCodeBench v6 80.0, Codeforces 2150 and τ²-bench 76.9.
- Gemma 4 is a generalist: it matches its peers on competition coding (LiveCodeBench) but trails them by 18-25 points on agentic repository work. Qwen and Mistral train their models with large-scale agentic reinforcement learning, which Gemma 4 lacks.

### Fresh, uncontaminated tasks

- SWE-rebench uses issues created after the models' training cutoffs. On its May-July 2026 window (111 problems, 65 repositories), Qwen3.6-27B resolved 31.2%, less than half its SWE-bench Verified score. Qwen3.6-35B-A3B resolved 24.7%.
- BenchLM lists Gemma 4 31B at 41.6% on SWE-rebench, but on an earlier window, so it can't be compared directly.
- Our own data shows the same drop: 31B solves 42% of our public dev tasks (10/24) but 12-14% of the hidden private-repo tasks.

### In this competition's harness

| Run (forum, public tasks, same harness and files) | Resolved |
|---|---|
| Gemma 4 31B, pass 1 / pass 2 (25 min, 50 calls) | 54/124, 53/123 |
| DeepSeek V4 Pro (same) | 58/124 |
| Qwen3.6-27B (same) | 59/123 |
| Gemma 4 31B, v19 harness, 15 min | 44/129, 49/129 |
| DeepSeek V4 Flash, same harness | 66/129 |

- Stronger models gain only 4-5 tasks of 124 here, against 25 points on SWE-bench Verified. 19 of 123 tasks (15%) flipped between Gemma's two identical passes.
- Of the 60 tasks Gemma failed in both passes, the two stronger models together solved 10. 48 were solved by nobody.
- **The likely reasons:** the 32k context with compaction, the short budgets, sparse issues (35 of 128 public issues name no code identifier, many just "Fixes #NNNN"), and tool output escaped twice. A 2026 study of agentic bug fixing points the same way: successful mini-SWE-agent runs used about 8.5-8.9k tokens on average against 15.5-17.6k for failed ones, and most stayed under 20k.

### Within the Gemma 4 family

- 31B solved 9-11/31 against 4 for 12B and 0 for E4B, using the same files (Dmitrii Gluzdov, local).
- 12B writes about twice as fast but writes about three times as much per task, so it is not faster. At 8 minutes it ran past 12 h on the scorer.
- 31B is the right base model. The E2B/E4B small-model bonus is a separate track (top public score there is 0.08).

### How other ~30B models were made good at this (not reachable here)

- DeepSWE trained Qwen3-32B with RL alone on 4,500 tasks (64 H100s for 6 days): 42.2% pass@1 and 59% with test-time scaling.
- SkyRL's SA-SWE-32B reached 39.4% at 40k context and 100 steps.
- SWE-smith (40.2%) and Skywork-SWE (38%) used SFT on large sets of trajectories.
- All of these use full fine-tuning or RL at a scale far beyond a rank-128 LoRA trained on Kaggle quota. Test-time scaling needs many rollouts per task, which a 6-8 minute budget can't afford. The forum's LoRA attempts match this: training loss falls, but the solve rate doesn't move.

## 7. What this means for us

1. **Run more draws of fewer configs.** One draw can't show a change smaller than about 3 tasks. Our first goal is to close the 2.5-task gap to Budget-Fit's mean, and that needs 2-3 draws per candidate.
2. **Test the time cap on the scorer, one change at a time.** For example, k2's files with `max_time_minutes: 8`. A second option is Budget-Fit's exact files, which have a known mean of 10.0, to calibrate the scorer and give us a final-pick candidate.
3. **Choose final picks by mean over draws, not by best public score.** A lucky public draw carries no luck into the private half, which is a different set of tasks. Two draws of the best config add about 0.9 expected private tasks over one.
4. **Drop LoRA, sub-agents, skills and graph tools.** Nothing in the public record shows a gain from any of them.
5. **Expect a low ceiling.** If much stronger models gain only about 4 tasks in this harness, prompt work on 31B can probably add 1-3 tasks above Budget-Fit's mean at most. Most of our near-term gain is in reaching that mean.

## Sources

- Leaderboard: `kaggle competitions leaderboard gemma-4-developer-agent -d` (2026-10-25 14:52 UTC).
- Dariush Afshar, [Gemma 4: Most-Run Public Config Averages 10/58](https://www.kaggle.com/code/dariushafshar/gemma-4-most-run-public-config-averages-10-58), [Gemma 4 LB: 58 Tasks, Bronze Is a 124-Team Tie](https://www.kaggle.com/code/dariushafshar/gemma-4-lb-58-tasks-bronze-is-a-124-team-tie), dataset [Gemma 4 Agent: Public Config Draws](https://www.kaggle.com/datasets/dariushafshar/gemma-4-agent-public-config-draws).
- Dmitrii Gluzdov, [Gemma 4: Public Agent Ideas and Evidence](https://www.kaggle.com/code/dmitriigluzdov/gemma-4-public-agent-ideas-and-evidence); forum [31B vs 12B vs E4B](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750974).
- verracodeguacas, [Budget-Fit Single Agent](https://www.kaggle.com/code/verracodeguacas/gemma-4-agent-budget-fit-single-agent); flexonafft, [Budget-Aware Coding Agent v2](https://www.kaggle.com/code/flexonafft/gemma-4-budget-aware-coding-agent-v2).
- Forum: [stronger models barely beat 31B](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168), [sampling/thinking/time/tool ablations](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250), [Kaggle runtime calibration](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747857), [time, budget and thinking (yiyu)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747696), [top dominated by LoRA?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748051), [LoRA SFT gains?](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750961), [identical ZIP, different scores](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750521), [edit timing](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/749198), [whole entry public (rodriguescarson)](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751973), [scorer conventions](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751707), [robust-edit](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747923).
- [Qwen3.6-27B model card](https://huggingface.co/Qwen/Qwen3.6-27B) (includes the Gemma 4 31B column); [Gemma 4 model card](https://ai.google.dev/gemma/docs/core/model_card_4); [vals.ai SWE-bench Verified](https://www.vals.ai/benchmarks/swebench) (2026-09-01); [SWE-rebench](https://swe-rebench.com/); [BenchLM: Gemma 4 31B](https://benchlm.ai/models/gemma-4-31b); [Mistral: Devstral 2](https://mistral.ai/news/devstral-2-vibe-cli/).
- [DeepSWE-Preview](https://huggingface.co/agentica-org/DeepSWE-Preview); [SkyRL-Agent](https://arxiv.org/pdf/2511.16108); [The Limits of Long-Context Reasoning in Automated Bug Fixing](https://arxiv.org/html/2602.16069v1).
