# What else can make Gemma 4 31B more accurate here (2026-11-07)

Web, papers, forum and our own traces, after k20 and k21 (both 17/40, like every 40-task run).
Each idea is mapped to something a submission can actually change: YAML fields the compiler accepts
(`adk_submission/schema.py`), prompts, generation config and budgets. No callbacks, no new tools.

## The big picture first

- **Scaffold changes barely move models of this size.** A pre-registered study (3 Gemma 4 sizes x 2 scaffold
  levels x 5 seeds, 104 public tasks) found the maximal scaffold (9 rules, graph tools, analyzer sub-agent)
  helped only E4B (10.0% to 15.4%); for 12B and 26B-A4B the 90% CI sat inside ±5 points
  ([Zenodo 23834104](https://zenodo.org/records/23834104)). This matches our 7 runs at 17/40 and the 110-run
  study's 20 flat interventions.
- **Settings sweeps on 31B are flat too** (forum 755066, 376 attempts): temperature 0 vs 1 tied twice,
  thinking 2k vs 4k tied twice, output 4k/6k/8k no dependable difference. Only top_p looked sensitive
  (0.5 / 0.8 / 1.0 = 3 / 4 / 6 of 10, tiny sample): don't lower it below our 0.95.
- **Public-set gains don't transfer.** TechNaom's agent solved 50% of 68 valid public tasks, then scored 0.05
  on the LB with thinking off at 5 min (forum 756400). Hidden tasks behave differently; thinking stays on.
- **Instruction following in agent loops is weak in general.** AgentIF (NeurIPS 2025): the best model met
  every constraint of an instruction only 27% of the time; conditional and tool constraints are the hardest
  ([paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/51bb3a8a33610a25aae074bfc51b1b1f-Abstract-Datasets_and_Benchmarks_Track.html)).
  Our record agrees: Gemma follows structure (budgets, sampling, tool set) and partly follows hard counts
  ("one check, one repair"), and ignores style and memory rules.

So the remaining levers are structural (what the model sees, and when), plus spending fewer calls on waste.

## Ideas, ranked

### 1. Clean handoff: a fixer that starts with a fresh context (`include_contents: none`)

- **What:** the compiler passes `include_contents` and `output_key` through to ADK (`builders/llm.py`).
  With `include_contents: none`, ADK's `_get_current_turn_contents` starts the agent's history at the
  latest event from the user or another agent. In a `SequentialAgent` of locator then fixer, the fixer sees
  only the locator's final reply plus its own steps, not the locator's reads and greps.
- **Why it might help:**
  - Compaction drops tool results from its summary, and compaction before the first edit solved 17/81
    against 51/79 in our runs (confounded by difficulty).
  - "The Complexity Trap" (JetBrains, NeurIPS 2025 workshop): simply dropping old tool outputs matched
    LLM summarisation on SWE-bench Verified at about half the cost
    ([arXiv 2508.21433](https://arxiv.org/abs/2508.21433)).
  - "Fail-Fast, Restart-Smart": restarting from a fresh context (with the old diff available) raised
    Qwen3.6-27B from 66.6% to 71.8% on SWE-bench Verified ([arXiv 2608.03222](https://arxiv.org/abs/2608.03222)).
  - Gemma's own docs suggest, for long-running agents, feeding a summary of prior reasoning back as plain text
    to avoid cyclical loops ([prompt formatting](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4)).
    The report is that summary, forced by structure instead of asked for in the prompt (k18's "memory"
    section was ignored).
- **Risks to check before any 31B run:**
  - The fixer would not see the task message, so the locator's report must restate the issue
    (expected behaviour, names, error text). Losing details here could cost more than it saves.
  - The locator overran its "6 calls" in k21 (mean 18). Nothing in YAML caps one sub-agent's calls.
    A stopping rule tied to an event ("reply as soon as you have read the function that needs changing")
    may work better than a count, but that is untested.
  - Any harness message authored as `user` mid-run (malformed-call nudges) would reset the fixer's history
    to that message. Check how swegemma authors nudges before relying on this.
- **Cheap test:** E4B smoke on `build/smoke3.txt`, checking the fixer's first prompt in the trace and tokens
  per call (the #13 lesson), then a 40-task 31B run against k17b on empty patches, first-edit call and time.

### 2. Stop `edit_file` calls breaking (calls are the binding budget)

- **Mechanism (our traces):** 212 broken edits in k11-k21. In 209 the `new_string` opens correctly and ends
  with a backtick, so the parser swallows `` `,old_string: `` and the edit arrives without `old_string`.
  Gemma writes `new_string` first in about 95% of edits.
- **Forum 756607 (Kai):** a one-line prompt fix cut affected calls from 4.5% to 1.2% and ended 60+ call retry
  loops. They didn't publish the line, and their run with it scored lower on the LB (one draw).
- **What we'd try:** one line in the editing rules, e.g. "In `edit_file`, write `old_string` first, copied
  from your last read, then `new_string`." This is unverified; the first test is whether Gemma follows it at
  all (argument order is visible in traces).
- **Expected size:** small. Our data says these calls waste calls, not solves (13 vs 13.7 predicted), but 16
  of 40 tasks still hit the 28-call cap.

### 3. Measure "coherence collapse" before acting on it

- An AWS study of 16,758 trajectories found the biggest edit-stage failure is reaching correct code and then
  overwriting it (39.7% of edit-quality failures on SWE-bench Verified)
  ([arXiv 2603.24631](https://arxiv.org/abs/2603.24631)).
- We can measure it for free: replay each failed task's `edit_file` calls from the traces and grade every
  intermediate tree in Docker. If many failed tasks passed at an earlier edit, "one check, one repair, then
  submit" (k15 cut later edits from 0.6 to 0.1 per task) becomes worth another draw.

### 4. Thinking budget 2,048

- Untested on 31B in our setup. Forum 755066 found 2k vs 4k tied on score twice. We estimated 2,048 trims
  about 10% of thought tokens (about 7% of agent time).
- It buys time, not solves, and k16 showed extra calls didn't convert. Only worth it if another change
  needs the time (e.g. idea 1's handoff turn).

## Not levers, or not available

- **Restart on predicted failure** needs a monitor model and a callback; submissions can't run either.
- **Budget tracker (BATS, [arXiv 2511.17006](https://arxiv.org/abs/2511.17006))** wants a running budget
  signal. We only have the harness's `budget_warning` (10 calls left) and the free `get_status`, which Gemma
  calls in 18 of 200 tasks. k20 moved the warning earlier with no effect.
- **Overthinking** ([arXiv 2502.08235](https://arxiv.org/abs/2502.08235)) correlates with failure, but cutting
  thinking to 1,024 cost solves (k9) and style prompts don't change Gemma's thinking (k7).
- **Graph tools:** 34/68 without, 32/68 with (McNemar p = 0.69, forum 756400). Same as our k5.
- **LoRA:** no team has shown a gain; one reports 0.00 (topic 755677).
- **`seed`:** now reaches vLLM (wheelhouse v28, topic 744566). It can't raise the mean.
- **Temperature, output tokens:** flat in every study.

## Side note: the small-model bonus

- $10,000 for the best E2B/E4B submission among final picks. The hosts' small-model board topped out at 0.08
  (about 5 of 58) on 10-24.
- Scaffolding does help E4B (+5.4 points, Zenodo study), unlike 31B.
- But a final pick spent on E4B is one fewer 31B draw for the main ranking. Worth a decision, not a default.
