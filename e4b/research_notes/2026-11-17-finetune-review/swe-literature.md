# Fine-tuning small models into SWE agents: what the literature says, and what we got wrong

Written 2026-11-17 (research helper). Facts carry a citation; lines marked **Inference** are mine.
Numbers come from the papers' HTML/PDF where marked "read"; from abstracts or secondary summaries where marked "(summary)". All scores are SWE-bench Verified pass@1 unless stated.

## Key papers

| Paper | Student size | Data (size, type) | Method | Result |
|---|---|---|---|---|
| SWE-Gym (Pan et al., 2412.21139) | Qwen2.5-Coder 7B / 32B | 491 successful trajectories (GPT-4o + Claude), OpenHands | SFT; also self-improvement RFT | 32B: 7.0 -> 20.6. 7B: 10.6 (SoRFT Table 1). Self-improvement: 7B 10.0, 32B 19.7 on Lite (summary) |
| R2E-Gym (Jain et al., 2504.07164, read) | Qwen2.5-Coder 7B/14B/32B | 3,321 successful Claude-3.5 trajectories from 2,048 envs, T=0.2, max 40 steps | full SFT, 2 epochs, lr 1e-5 | 7B 1.8 -> 19.0; 14B 4.0 -> 26.8; 32B 7.0 -> 34.4. With thoughts 34.4 vs without 30.4 (32B). 14B saturates at ~800 trajectories |
| SWE-smith (Yang et al., 2504.21798) | Qwen2.5-Coder 7B / 32B | 5,016 Claude-3.7 trajectories (max 3 per task) | SFT | 7B 15.2, 32B 40.2 (Table 3). 32B with 500 trajectories: 28.2 |
| SWE-Protégé (Kon et al., 2602.22124, read) | Qwen2.5-Coder-7B | re-ran SWE-smith 7B scaling | SFT | 7B: 2.2% at 100 trajectories, 17.0% at 2.4k, **11.8% at 5.0k** (regression); 31% of post-SFT 7B trajectories loop >10 steps (Sec. 4, Fig. 6). Their 42.4% needs a live expert at test time: not applicable |
| OEC (2512.14895, read via alphaxiv) | Qwen2.5-Coder 7B / 32B | 7B: 8,943 rows; 32B: 961 OEC + 2,000 BC | student rolls out, expert takes over at random turn; loss only on expert turns | 7B 20.8 vs SWE-smith-7B 15.2; 32B 40.0. Fully on-policy self data: no gain at 7B, hurts 32B. No masking of student turns: 31.8 vs 40.0 (Table 2) |
| SoRFT (Ma et al., 2502.20127, read) | Qwen2.5-Coder 7B / 32B | 30k issue/PR pairs; 60k CoT subtask samples from Claude-3.5, rejection-filtered by overlap with gold file/function/line/edit; 30k for RL | Agentless pipeline; RFT SFT then PPO with F-beta (beta=3) rewards per subtask | 7B: 7.6 -> 18.0 (SFT) -> 21.4 (+RL). File hit 59.8 -> 77.8, function 51.2 -> 66.4, line 17.2 -> 23.6 (App. E Table 4). Plain hit-score reward was hacked (shorter reasoning); F-beta fixed it (Sec. 5) |
| Lingma SWE-GPT (2411.00622, read) | Qwen2.5 7B / 72B | ~90k PRs; first 10 iterations from GPT-4o, then self-generated | iterative RFT: keep if location Jaccard >= 0.6 and patch CodeBLEU > 0.5; keep localization part even if patch fails; restart from base each round; curriculum on unsolved | 7B 18.2, 72B 30.2. No per-round gains reported |
| SWE-Fixer (2501.05040) | 7B retriever + 72B editor | 110k issues; 80k retrieval, 70k CoT editing | BM25 top-30 files, 7B picks files from skeletons; 72B edits | 32.8 (72B editor). Two model calls per task |
| SWE-RL (Meta, 2502.18449) | Llama-3.3-70B | 273k PR seeds | GRPO, reward = difflib similarity to gold patch, -1 malformed; Agentless-mini | 41.0. SFT baseline lower and lost out-of-domain skills (abstract) |
| Kimi-Dev (2509.23045) | Qwen2.5-72B | 150B tokens mid-training + RL on editing | Agentless training as skill prior; 5k agent trajectories on top | 60.4 Agentless, 48.6 as agent. RL targeted editing because localization was already strong after mid-training (summary) |
| DeepSWE (Agentica, 2025) | Qwen3-32B | 4,500 R2E-Gym tasks | RL only (GRPO variant), 64 H100 x 6 days | 42.2 (avg of 16 runs), 59 with TTS |
| Nebius (Golubev et al., 2508.03501) | Qwen2.5-72B | SWE-rebench tasks | RFT then DAPO, 131k ctx | 11.4 -> 20.5 (RFT) -> 39.0 (RL) |
| Skywork-SWE (2506.19290) | Qwen2.5-Coder-32B | 8,209 validated trajectories | SFT | 38.0; log-linear in data, no saturation at 8k (summary) |
| SWE-Dev (2506.07636) | 7B / 32B | scaled trajectories, LLM filter | compared RFT, KTO, OREO: RFT best | 7B 23.4, 32B 36.6 (abstract) |
| SWE-Lego (2601.01426) | Qwen3-8B / 32B | 18k validated expert trajectories, 32k tasks | SFT + step-level error masking + curriculum | 8B 42.2 SFT only (summary) |
| SWE-Fuse (2603.07927, read) | Qwen3-8B / 32B | 14,350 Gemini-3 trajectories, ~28 turns, ~19.7k tokens each | SFT + RLOO | 8B 7.6 -> 43.0. SFT-only scaling on 8B (200-task subset): 13.5 -> 39.0 |
| SWE-Spot (2601.21649) | Qwen3-4B | Gemini-2.5-Pro, repo-specific | SFT, "repository-centric" | ~19.3 (summary). Needs the target repo at training time: not applicable to private repos |
| ToolTrain (2508.03012) | Qwen 7B / 32B | issue localization only | RFT then tool-integrated RL, reward nDCG@k | 7B function Recall@5 62.4, resolve 14.0 (summary) |
| SRFT (2605.10674) | not read | | RFT vs masking bad steps in failed runs | RFT +2.4, SRFT +3.7 to 32.2 (abstract) |
| On-policy distillation (Thinking Machines blog, read) | Qwen3-8B | 77k prompts, 4 samples each | student samples, teacher scores each token (reverse KL) | AIME'24 60 -> ~70 in 150 steps; ~9-30x cheaper than SFT scaling; LoRA r32 gap to full FT 13% after SFT, 6% after OPD |
| Learnability gap (Li et al., 2502.12143) | <= 3B | math | SFT on long vs short CoT, big vs small teacher | Small students learn better from short CoT and smaller teachers; mixing 1:4 helps (+7-8 pts) |

## 1. Data volume and type

- **Every paper that moved a 7-8B agent used thousands of full multi-turn trajectories from a strong teacher, with the teacher's real reasoning, filtered by execution.**
  - 7B gains: SWE-Gym 491 traj (to 10.6), R2E-Gym 3.3k (1.8 -> 19.0), SWE-smith 5k (15.2), SWE-Fuse 14k (to 43 with RL), SWE-Lego 18k (42.2).
  - Small students are fragile to volume: SWE-smith 7B regressed from 17.0 at 2.4k to 11.8 at 5k (SWE-Protégé Sec. 4).
- **Reasoning text matters:** R2E-Gym drops 34.4 -> 30.4 when thoughts are removed. The teacher's thoughts there are its real deliberation at decision time, not written afterwards.
- **No paper I found trains on gold paths with hindsight rationales and reports a gain.** The closest:
  - SWE-RL's SFT baseline (synthetic CoT on PR data) lost to RL and lost general skills (abstract).
  - Thinking Machines: off-policy students "copy a teacher's style and confidence without its accuracy".
  - STaR's rationalization (answer given as a hint) works for short QA, but the hint is removed before training and rationales are the model's own.
- **Inference:** our `e4b-t6-r16` result (reasoning 4,683 -> 352 chars, first-edit 8% -> 6%) is the expected outcome: the notes were written by a teacher who knew the fix, so they are short, confident and carry no search. The model learned the format. 1,651 single-path episodes with no wrong turns is also below the 3k+ the 7B papers needed, and every one of them is off-policy.

## 2. Where small models gain

- **Localization is where small models gain most visibly, and it is cheap to reward.**
  - SoRFT 7B: file hit 59.8 -> 77.8, resolve 7.6 -> 21.4 (Agentless, Table 1, App. E). No ablation without the localization subtasks, so the share of the gain from localization is not isolated.
  - Lingma keeps localization steps even when the patch fails (Sec. 3.2): localization data is used separately.
  - SWE-Fixer uses a separate 7B model only for file choice.
  - Loc2Repair (2606.30963, summary): resolve 44.7 -> 48.9 with predicted localization, 52.4 with gold.
  - Kimi-Dev put RL on editing only because localization was already strong after 150B tokens of mid-training: not our situation.
- **Pipelines help small models:** SoRFT-7B (pipeline) 21.4 against agentic 7B SFT models at 10-19 on similar data budgets in 2025. Agentic 8B models only passed that with 14-18k trajectories (SWE-Fuse, SWE-Lego).
- **Inference for us:** E4B's main failure is the wrong file (AGENTS.md 2026-11-12: 13-15 of 34-35 failed tasks). Our RS run and our headroom eval both start *after* the gold file has been read, so they train and measure the edit, not localization. That is the part that fails least.

## 3. Rejection sampling

- **Thresholds:** binary (tests pass) in SWE-Gym, R2E-Gym, SWE-smith; partial overlap in SoRFT (any overlap with gold location or lines) and Lingma (location Jaccard >= 0.6, CodeBLEU > 0.5). None uses an exact-AST gate; ours is stricter than anything published, which is why 47% of base samples land in an unjudged `edit_other` bin.
- **Rounds:** Lingma ran 90 iterations, retraining from the base every 10 (no per-round gains published). ReST-EM (2312.06585): gains mostly in the first 1-2 iterations, then overfitting on small problem sets (APPS regressed after iteration 1). SWE-Gym self-improvement gave 7B 10.0 on Lite.
- **Samples and temperature:** R2E-Gym sampled at T=0.2, Lingma inference at 0.3; RFT (Yuan et al., 2308.01825) found the number of *distinct* correct paths is what matters, with weaker models gaining more. Our T=0.6, 4 samples is in range.
- **Training only one turn:** SoRFT and SWE-Fixer train single-step subtasks, but inside a pipeline that asks for exactly that step at inference. OEC masks student turns and trains only expert turns: the closest analogue to our "loss on the winning turn". I found no paper training only the first-edit turn of an agent trajectory.
- **Is 387 rows too few?** Probably, but the bigger issue is what the rows contain:
  - 583 winners on 246 of 1,592 episodes; winners cluster on easy episodes (13 from 5 in the first 94 samples). The model is being trained on what it already does.
  - The prefix is the teacher's search path with teacher notes as earlier thoughts, a state E4B never reaches by itself (OEC Sec. 4.3: student-expert divergence grows from turn ~10).
  - Flat (18 vs 20 of 236) is what ReST-EM-style first rounds give when the problem set is easy for the model and small.

## 4. RL feasibility

- **Published SWE RL runs are far beyond our compute:** DeepSWE 64 H100 x 6 days; Nebius 72B; SWE-RL 70B. SoRFT used PPO on 30k samples on a cluster.
- **Single-step rewards are what make RL cheap:** SoRFT's F-beta on file/function/line/edit, ToolTrain's nDCG@k, SWE-RL's difflib similarity. A hit-or-miss reward was hacked by shorter reasoning in SoRFT (Sec. 5); use F-beta or similarity, not binary.
- **8 GB is likely too small for E4B GRPO:** Unsloth documents Gemma 4 E2B GRPO at 9 GB and E4B LoRA training at 10-17 GB (Unsloth Gemma 4 docs). With 5k-token prefixes and groups of 4-8 it will not fit next to our PLE-offload trick. **Inference:** possible on one Kaggle L4 (24 GB, bf16) per process.
- **Inference, budget:** single-turn file-choice GRPO (issue + tree + grep hits -> list of files, reward F-beta on gold files), 8 prompts x 8 samples x ~600 output tokens per step, ~200 steps: about 1M generated tokens plus training, roughly 4-8 h on 4x L4 = 8-16 quota hours. Multi-turn agentic RL is out of reach in 15 days.
- I found no published RL on a <= 4B model for SWE localization or edits with LoRA on one consumer GPU.

## 5. Distillation

- **Yes, real teacher reasoning on the student's own states is the evidence-backed form:**
  - OEC: expert takes over a student rollout at a random turn, loss only on expert turns: 7B 15.2 -> 20.8 with no new task data; fully on-policy self data did nothing at 7B.
  - On-policy distillation (Thinking Machines): student samples, teacher logprobs per token; reaches RL-level results at 1/10 or less of the compute, and works with LoRA.
- **Caveat for E4B:** small students learn better from short CoT and smaller teachers (Li et al., 2502.12143, <= 3B). 31B's thoughts are long; mixing 31B traces 1:4 with E4B's own winning traces matches their recipe.
- **Inference:** sampled-token reverse KL needs only the 31B's log-prob of each E4B token: one prefill per sequence through vLLM `prompt_logprobs` on Kaggle, no 31B decoding. Gemma 4 sizes share the 262k vocab (to check before relying on it).

## 6. Evaluation

- Papers report on SWE-bench Verified (500 tasks), several averaging 16 runs (DeepSWE). 7B differences under 2-3 points are routinely treated as noise.
- **Our proxy is too small and starts in the wrong place:**
  - 20 of 236 (8.5%) has a 95% CI of +-3.6 points. Detecting 8% -> 12% at 80% power needs about 880 samples per arm, before accounting for clustering (only 8 of 59 tasks had any success).
  - It starts after the gold file is on screen, so it can't see localization.
  - Exact AST match ignores alternative correct fixes (47% `edit_other`).
- **Inference:** add (a) a from-scratch metric: from the task message, does the first `edit_file` target a gold file, and does it overlap the gold lines (SoRFT-style F-beta); (b) a larger holdout: the ~1,030 episodes that failed teacher checks still have gold edits and can be evaluated; most share repos with training, so keep only repos with no training episode, or move whole repos out of training.

## What we got wrong (summary)

- Trained the format of hindsight notes instead of reasoning (papers use the teacher's real thoughts, R2E-Gym -4 points without them).
- Trained and measured on off-policy prefixes chosen by a teacher, skipping localization, which is E4B's main failure.
- Used an exact-AST gate: low yield, easy-task bias, no partial credit.
- Read 18 vs 20 of 236 as a result; it is inside +-3.6.
- Expected 1.6k single-path episodes to move a 4B agent; published 7B agents needed 3k-18k full trajectories, and one 7B run regressed with more.

## Ranked actions

1. **Fix the eval before training more.** From-scratch E4B rollouts on a holdout of ~200 episodes (the 93 holdout plus teacher-rejected ones from repos moved out of training) in a local tool emulator over the sparse checkouts (grep/read/edit; we already emulate `git grep` byte-exact), 4 samples each. Metrics: first edit in a gold file; F-beta line overlap with gold; AST match. Cost: 4-6 h of build, ~3 h of local sampling. Effect: lets every later step be judged. Confidence high that it's needed.
2. **On-policy RFT for localization plus the edit, whole trajectory.** E4B samples full runs from the task message in that emulator, T 0.6-0.8, 4-8 per task on ~1,000 train tasks. Keep runs whose first edit lands in a gold file with F-beta >= 0.5 (SoRFT/Lingma thresholds); train all assistant turns of the kept runs; cap 2 per task; 1-2 rounds, restarting from base each round (Lingma). Cost: ~10-15 h local sampling per round, ~5 h training. Expected: file-hit gain like SoRFT's (+18 points at 7B) is the best case; hidden-task gain maybe +0-2 of 58. Confidence low-medium.
3. **31B takes over E4B's rollouts (OEC).** E4B rolls out to a random turn, 31B continues to its first edit with real reasoning, filter by gold file/overlap, loss on 31B turns only; mix 1:4 with E4B's own winners. Cost: ~8-12 Kaggle quota hours for ~1,500 continuations, plus emulator work on Kaggle. Expected: the only published 7B gain from extra supervision on the same tasks (+5.6 points). Confidence medium on the method, low on transfer to E4B's capacity.
4. **Single-turn file-choice GRPO on Kaggle L4** (issue + tree + first grep output -> files; F-beta reward), only if 2 shows file choice moves at all. Cost: 8-16 quota hours. Confidence low.
5. **Stop:** more epochs on the 387 rows, SFT on teacher notes, any exact-AST-only gate.

Overall: published 4B-class agents reach about 17-19% on Verified only after thousands of strong-teacher trajectories. With 15 days of free compute, expect at most a small gain for the E4B entry; treat this as an option on the small-model bonus, not a path to the main board.

## Sources

- SWE-Gym https://arxiv.org/abs/2412.21139 ; R2E-Gym https://arxiv.org/html/2504.07164v1 ; SWE-smith https://arxiv.org/abs/2504.21798
- SWE-Protégé https://arxiv.org/abs/2602.22124 ; OEC https://www.alphaxiv.org/abs/2512.14895 ; SoRFT https://arxiv.org/html/2502.20127v1
- Lingma SWE-GPT https://arxiv.org/html/2411.00622v1 ; SWE-Fixer https://arxiv.org/html/2501.05040v3 ; SWE-RL https://arxiv.org/html/2502.18449
- Kimi-Dev https://arxiv.org/abs/2509.23045 ; DeepSWE https://huggingface.co/agentica-org/DeepSWE-Preview ; Nebius https://arxiv.org/html/2508.03501v1
- Skywork-SWE https://arxiv.org/abs/2506.19290 ; SWE-Dev https://arxiv.org/abs/2506.07636 ; SWE-Lego https://arxiv.org/abs/2601.01426 ; SWE-Fuse https://arxiv.org/html/2603.07927v1
- SWE-Spot https://arxiv.org/abs/2601.21649 ; ToolTrain https://arxiv.org/html/2508.03012v2 ; SRFT https://arxiv.org/abs/2605.10674 ; Loc2Repair https://arxiv.org/abs/2606.30963
- On-policy distillation https://thinkingmachines.ai/blog/on-policy-distillation/ ; Learnability gap https://arxiv.org/abs/2502.12143
- ReST-EM https://arxiv.org/abs/2312.06585 ; RFT scaling https://arxiv.org/abs/2308.01825 ; STaR https://arxiv.org/abs/2203.14465
- Unsloth Gemma 4 training https://unsloth.ai/docs/models/gemma-4/train
