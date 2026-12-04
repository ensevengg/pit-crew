# AGENTS.md

Context for AI coding agents (and humans) working in this repo. Read this before doing anything.
Keep it current: if you learn something non-obvious, or a fact here turns out wrong, update this file in the same change.

## What this repo is

- **pit-crew is an entry for the Kaggle competition [Google - The Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent).**
- The task is SWE-bench style: an agent gets a Python repo and an issue, edits the code, and its git diff is graded by hidden pytest tests.
- **We do not submit Python code.** The submission is a folder of declarative YAML, prompts, and optional LoRA adapters that the organisers' harness (`swegemma`, built on Google ADK) compiles and runs.
- The work here is mostly:
  - writing the agent config and prompts in `submission/`,
  - training LoRA adapters,
  - local tooling to run and score the agent before spending a real submission.

## Scoring and rules (these constrain everything)

- **Score = the fraction of hidden tasks whose patch passes their tests** (about 120 tasks, from private repos that are not in the training data).
  - The public leaderboard uses 50% of the tasks; the final ranking uses the rest.
  - A task passes only if pytest exits 0, at least one test passed, and every required test passed (not skipped).
- **One base model per submission**, one of:
  - `gemma-4-31b-it-qat-w4a16-ct`
  - `gemma-4-12b-it-qat-w4a16-ct` (vLLM needs `--hf-overrides '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}'`)
  - `gemma-4-e4b-it-qat-w4a16-ct`
  - `gemma-4-e2b-it-qat-w4a16-ct`
- **LoRA adapters are allowed.** Each agent in the tree may use a different one, but all must fit the single base model.
  - Format: `adapters/<name>/adapter_config.json` + `adapter_model.safetensors` (PEFT). Max rank 128.
  - Train on the unquantized weights (e.g. `gemma-4-e2b-it`), then serve on the quantized `-qat-w4a16-ct` model.
- **Context window is 32,768 tokens**, and the harness compacts history automatically (threshold 14,336 tokens).
- **Time: 12 h for the whole run.** Going over fails the entire run, not just one task.
  - Tasks run one after another. The 12 h includes sandbox setup but not the test/verification phase.
  - At about 120 tasks that is roughly 6 min per task, all-in.
  - `max_time_minutes` in `eval_config.yaml` measures only the agent loop (setup excluded), so set it below 6 to leave room for setup.
- **Turns are limited by time, not by a fixed count.** `max_tool_calls`/`max_turns` are ours to set.
  - The "under 8-10 turns" line in the starter `system.md` only matches the starter's 10-call budget.
  - The real cost per turn is generation time, mostly thinking tokens.
- **Submission limits:**
  - 1 submission per day, 1 pending at a time, 2 final picks, team max 5.
  - Unzipped size under 3 GiB, including adapters.
  - Allowed extensions only: `.yaml .yml .md .txt .py .json .safetensors`. No symlinks, no `..` paths.
- **Deadlines (23:59 UTC):**
  - 2026-11-12: optional paper track.
  - 2026-11-25: entry and team merger.
  - 2026-12-02: final submission.
- **Scoring hardware:** 4x NVIDIA L4 (96 GB total), vLLM with tensor parallel 4, `gpu_memory_utilization 0.90`.
  - Each task sandbox gets 4 GiB RAM and 2 vCPUs.

The full harness spec is `data/competition/HARNESS_README.md` (after downloading the data). It is the source of truth; prefer it over this summary.

## The submission folder

`submission/` is zipped with `agent.yaml` at the root of the archive.

```
submission/
  agent.yaml            root agent (required)
  eval_config.yaml      per-task budgets: timeout_seconds, max_tool_calls, max_time_minutes, max_turns
  configs/sampling.yaml generation settings, pulled in with !include
  prompts/*.md          system prompts, pulled in with !include
  sub_agents/*.yaml     sub-agents / agent_tool configs
  adapters/<name>/      optional LoRA adapters
  skills/<name>/SKILL.md optional ADK skills
```

- **Agent types:** `LlmAgent` (default), `SequentialAgent`, `ParallelAgent`, `LoopAgent`.
- **Tools the harness provides (the only ones available):**
  - `run_command`, `read_file`, `edit_file`, `write_file`
  - `get_code_neighbors`, `search_similar_code`, `get_code_subgraph`: graph and embedding tools over the repo.
  - `get_status`, `submit_patch`: these two are free and don't count toward `max_tool_calls`.
- **Tool output limits:** `read_file` returns at most 150 lines or 10,000 chars; command output is cut at 5,000 chars.
- **Generation config:**
  - `max_output_tokens` and `thinking_budget` are each capped at 32,768.
  - Use `thinking_budget` + `include_thoughts`, not `thinking_level` (vLLM drops it).
- **Final result (private leaderboard, checked 2026-12-05): 0.15**, from both picks (#15 and #26 each scored 0.15 private), tied at ranks about 1,285-2,200 of 7,238 teams (top private score 0.34). Public: best 0.20, rank 587 of 7,238. The best private score of any of our submissions was 0.17 (#22, k32), which wasn't picked. Over the 20 scored 31B submissions, public and private scores are uncorrelated (r = -0.16), and k25's six draws scored 0.12-0.15 private. Every score is in `docs/data/submissions.csv` (chart: `scripts/plot_scores.py`).
- **Repo made presentable (2026-12-05):**
  - `submission/` now holds the final pick: k25's exact files (commit f1798d4), not k22 on E4B.
  - The README was rewritten as a project page.
  - `research_notes/` and `GLM-Research/` moved to `archive/`, which is gitignored and kept on disk only. Paths in this file point there.
  - Third-party material is no longer tracked: other teams' configs and datasets, forum dumps, leaderboard copies, the organisers' notebook and competition task data.
  - History was rewritten with `git filter-repo` to strip `research_notes/`, `GLM-Research/`, `stuff-from-kaggle/`, `grepcmp.json` and `e4b/research_notes/*/intel/` from every commit, then force-pushed to `main`. The pre-rewrite repo is backed up at `../pit-crew-backup-2026-12-05.git` (a mirror clone). Local `refs/t3/*` checkpoint refs were left unrewritten and never pushed.
- **Final picks (decided 2026-12-01): #15 (ref 58174098, 0.20) and #26 (ref 58953668, 0.18), both k25's exact files.** #28 scored **0.17 (10 of 58)**, so k25 drew 12, 10, 8, 11, 10, 10 (mean 10.2) against 7, 7, 9, 5, 9 for every derivative. No further draws: the maintainer ended submissions there. The picks must be ticked on the Kaggle Submissions page before 2026-12-02 23:59 UTC (2026-12-03 05:29 IST); otherwise Kaggle auto-picks the top public scores.
- **Before that (2026-11-30, 12:07 IST):** #28 (ref 59143527), a sixth draw of k25's exact files (checked identical to f1798d4), zipped from `build/k25-submission/`. #27 scored **0.17 (10 of 58)**: k25 draws 12, 10, 8, 11, 10 (mean 10.2). Finals stay #15 and #26 unless #28 scores 0.20+. A 2026-12-01 draw only if #28 scores by about midday IST (it would land roughly 6 h before the deadline).
- **Before that (2026-11-28, 17:55 IST):** #27 (ref 59052254) is a fifth draw of k25's exact files (`build/k25-submission/`, checked identical to commit f1798d4), zipped straight from that folder. #26 scored **0.18 (11 of 58)**, so k25 has drawn 12, 10, 8, 11 (mean 10.25) against 7, 7, 9, 5, 9 for every derivative: the additions hurt, the board didn't drift. Plan to the end: one k25 draw a day through 2026-11-30 (the last that scores before the 2026-12-02 23:59 UTC deadline at 24-29 h turnaround); finals = the two best public k25 draws (now #15 0.20 and #26 0.18).
- **Before that (2026-11-26, 20:45 IST):** #26 (ref 58953668) is a fourth draw of #15's exact files (k25, `build/k25-submission/`, checked byte-identical to commit f1798d4), zipped straight from that folder as `submission.zip`. Drift control: k25 drew 12, 10, 8; every derivative since drew 7, 7, 9, 5, 9. About 10 or more says the additions hurt (finals: k25 plus the best k13-family draw); about 7 or less says the board drifted, and k35c2 stays in the running for a final pick; 8-9 settles nothing (SD about 1.5).
- **Before that (2026-11-24, 22:28 IST):** #25 (ref 58841182) is k35-combo2, files in `build/k35-combo2-submission/` (byte-identical to the `k35c2` notebook run's copy), zipped straight from that folder as `submission.zip`. Its 40-task run `k35c2` solved 18/40, the best on `eval/kaggle40.txt`, at 289 s Phase 1 per task (just over the 285 s rule). Read against the k25-based draws (12, 10, 8, 9, 5): 11 or more earns more draws; a runtime failure would mean its slightly slower pace didn't fit the hidden tasks. **Scored 0.15 (9 of 58)**, below its own bar of 11; `total_bytes` 82,721 (healthy, second lowest of the 31B draws). It finished inside 12 h, so 289 s per task fits. The best notebook run so far (18/40) drew an ordinary 9, so 40-task notebook runs still don't rank configs. Every k25 derivative since #16 has drawn 7, 7, 9, 5, 9 (mean 7.4, prompts 680-955 words) against k25's own 12, 10, 8 (534 words); the longer prompts were also all drawn later (11-17 on), so prompt length and drift are confounded. Plain k25 hasn't been drawn since 11-15.
- **Before that (2026-11-23, 05:15 IST):** #24 (ref 58747193) is k34-skills, files in `build/k34-skills-submission/`: k25 plus a `repo-scout` ADK skill (call 1 `run_skill_script(skill_name="repo-scout", file_path="scripts/install.py")` installs a `pc` CLI; then `pc locate/show/tests/test/run` through `run_command`), Locate and Verify pointed at `pc` with `git grep`/`read_file` as fallback, `max_tool_calls` 29 (the install counts). Zipped straight from that folder. No 31B run. E4B smoke (`results/e4b-k34skills-smoke`, 5 tasks, then `-smoke2`, 3 tasks after rewording the "not found" line to send the model back to the install): the model installed first in 4 of 8 runs; when it skipped, `pc` returned not found and it fell back to `git grep` (k25 behaviour); every installed run used `pc locate` next; 3 of 8 solved, 8 of 8 patches clean (no `.adk_exec` or `/tmp` files), no harness errors, agent time 41-212 s. Read against the k25-based draws (12, 10, 8, 9): 12 or more earns more draws; 0.00 would point at the scorer's skill path (topic 758547), so check `total_bytes` first; 7 or less points to harm. **Scored 0.08 (5 of 58), the lowest 31B draw since #5.** `total_bytes` 78,310: not the 3,230 crash signature, but below every earlier 31B draw (86-115 K, E4B band), so the run wrote less patch output. About 3 tasks under the k25 mean, z about -3: read as harm from the skill, not noise. Skills are dropped.
- **Before that (2026-11-21, 17:47 IST):** #23 (ref 58665865) is k33, files in `build/k33-submission/` (k25 plus the "# Lines with backslashes" section, `edit_file` kept, no JSON-escape line), zipped straight from that folder (no directory entries) and named `submission.zip`. Not run on any model. The first try returned 400 on CreateSubmission; the retry used an ASCII-only description (the first had ＼ in it) and the file name `submission.zip`, so one of those two is the likely cause. Kept at 8 min / 28 calls: the trace replay in this session (nine 8-minute 31B runs, 151 solved task runs, timed by each run's last landed edit) loses 0.4 solved runs per 40 at 7 min, 1.1 at 6.5 min, and 2.4 at 24 calls (k20 also doubled empty patches), and each loss grows if the scorer's machines are slower. Read against this week's draws (8, 7, 7), not #15's 12. **Scored 0.15 (9 of 58)**, two above k29 and k32; it finished inside 12 h, though the maintainer reports scoring took long (no runtime is shown). k13-family draws are now 11, 11, 10, 12, 11, 10, 8, 7, 7, 9 (mean 9.6); k25 plus at most one section: 12, 10, 8, 9 (mean 9.75). 9 against 8, 7, 7 is inside one draw's noise (SD 1.56), so it neither credits the backslash section nor rules out drift; dropping the JSON-escape line is at least not harmful.
- **Before that (2026-11-19, 18:20 IST):** #22 (ref 58560454) is k32, files in `build/k32-submission/`, zipped straight from that folder (no directory entries). Its only 31B run was the 13-task `k32h` (6 of 13, 336 s Phase 1, passing its rules); no 40-task timing run, by the maintainer's choice: **from 2026-11-19 new arms are tested on the daily submission instead of 40-task notebook runs**, to save GPU quota. Read against the k13 family (11, 11, 10, 12, 11, 10, 8, 7; mean 10.0): 12 or more earns more draws; 8 or less points to harm; a runtime failure would mean the edit command's longer outputs or retries slowed hidden tasks. `submission/` was not changed. **Scored 0.12 (7 of 58)**, the same as k29: 31B draws since #15 are 12, 11, 10, 8, 7, 7. k29 and k32 share one added line, the JSON-escape line ("a backslash in the file appears as `\\`"); k25's identical files had already fallen 12, 10, 8. Checked 2026-11-21: #15, #19 and #20 are byte-identical to commit f1798d4, and the wheelhouse (swegemma 0.2.11, adk-submission 0.2.13, vLLM 0.19.1) hasn't changed since 2026-10-12, so the files and harness didn't change between those draws. The hosts say inference isn't deterministic (topic 760126). Three identical draws spread by 4 or more about 25% of the time at SD 1.56. The chronological slide of the k13 family (11, 11, 10, 12, 11, 10, 8, 7, 7) has a one-sided Kendall permutation p of about 0.007, but it mixes configs; without k29 and k32 it is p about 0.11.
- **Before that (2026-11-18, 02:47 IST):** #21 (ref 58482231) is k29, files in `build/k29-submission/`, zipped straight from that folder, submitted without a 31B timing run by the maintainer's choice (to use the day's slot). **Scored 0.12 (7 of 58)**, the lowest 31B draw since #6: k13-family draws are now 11, 11, 10, 12, 11, 10, 8, 7. Suspect: k29's lines (the JSON-escape line may raise broken `edit_file` calls: tasks with one were 7 of 40 in k30 and 5 of 13 in k31r, both built on k29, against 2-5 of 40 in k17b, k23, k26). Not proof (z about -2 against the family mean, one draw); k29 is dropped and new arms build on k25. `build/k32-submission/` = k25 with `edit_file` removed and every edit made through one quoted-heredoc `run_command` (the tools-top idea from `archive/research_notes/2026-11-18-next-round/tools.md`, without k29's lines); validated; 6 of 13 on the hard tasks in `k32h`, passing its rules (see "Result of k32h"). k29 = k25 plus the 2026-11-18 levers round's prompt changes #1-#4: a `git log -n 8 -- file` (and `git show` on a matching commit) line in Locate; Verify with `python3 -m pytest path/x_test.py -q -k name`, tests possibly `*_test.py` next to the module, fallback `python3 path/x_test.py ClassName.test_name` (the `python -m unittest` fallback is gone); an absl `UnparsedFlagAccessError` line; two Editing lines (tool results are JSON-escaped, write the file's real characters; run Python as a quoted heredoc, never `python -c`); the issue pinned at the end with `{problem_description}`. Sampling and budgets unchanged. Read against the k13 family (11, 11, 10, 12, 11, 10, 8): 12 or more earns more draws; a runtime failure would point at the issue pin or the extra `git log` calls. `submission/` was not changed.
- **Before that (2026-11-16, 05:18 IST):** #20 (ref 58405289) is a third draw of #15's exact files (k25 on 31B, `build/k25-submission/`), zipped straight from that folder. `submission/` was not changed and still holds k22 on E4B.
- **Before that (2026-11-14, 00:58 IST):** #19 (ref 58319302), the second draw of the same files, scored 0.17 (10 of 58). k25 has now drawn 12, 10.
- **Before that (2026-11-13, 01:00 IST):** `submission/` holds k22's files with the model swapped to `gemma-4-e4b-it-qat-w4a16-ct` (the exact files of `e4b/results/e4b-loc-k22-1/submission`), submitted as #18 (ref 58283198, scored 0.03: 2 of 58, below #17's 4): locator, then a fresh-context fixer, on E4B. Copy in `e4b/build/k22-e4b-submission/`. See the twentieth round in "Results" and "#18's plan".
- **Before that (2026-11-11, 17:30 IST):** `submission/` held k25's exact files with the model swapped to `gemma-4-e4b-it-qat-w4a16-ct`, submitted as #17 (ref 58236792, scored 0.06: 4 of 58): our first small-model draw, to see where we stand on the small-model board (`ryanholbrook/gemma-4-developer-agent-small-model-leaderboard`). Copy in `e4b/build/k25-e4b-submission/`. For 31B, k25 is in `build/k25-submission/` and k27 in `build/k27-submission/`.
- **Before that (2026-11-11 IST, 2026-11-10 UTC):** `submission/` held k27, submitted as #16 (ref 58213672) without a 31B run, by the maintainer's choice (no GPU quota left): k25 plus two command templates. Locate shows the whole function with `grep -A60 "def name" path/file.py` after the `git grep -n` and asks for 150 lines per `read_file`; the pytest example ends in `2>&1 | tail -n 40`. Copy in `build/k27-submission/`; see "Added 2026-11-11" for the E4B smoke and the trace evidence.
- **Before that (2026-11-10 IST, 2026-11-09 UTC):** `submission/` held k25, submitted as #15 (ref 58174098) without a 31B run, by the maintainer's choice: k13's exact files (commit 6c0710d) with the call plan's "After call 20, explore nothing new" line replaced by two lines keyed on the harness's `budget_warning` (GLM round 3, C1): once it appears, explore nothing new, and if no source file is edited yet, make a best-guess edit within 2 calls; at 5 or fewer calls left, one check, then `submit_patch`. Copy in `build/k25-submission/`. E4B can't test it (it rarely reaches call 18). The k24 broken-edit line is not in k25 (`build/k24b-submission/`).
- **Before that (2026-11-09, not submitted):** `submission/` held k24: k13's exact files (commit 6c0710d) plus one Editing line: when a tool error says a mandatory parameter is missing, don't resend the call; make the edit with a `python3 - <<'EOF'` script through `run_command`. It targets the broken-edit spirals (see "Added 2026-11-09"). Not submitted yet and not run on 31B. E4B smoke (`e4b/results/e4b-k24-smoke` against `e4b/results/e4b-k13-smoke5`, `build/smoke-k24.txt`, 5 tasks): 1/5 solved in both, agent time 193 s against 194 s, output per task 6,454 against 6,537 tokens. The line had one chance to fire (rich_3278, two broken calls) and was not followed: the model read the error as "I truncated `old_string`" and retried `edit_file`. The line was then reworded ("your `old_string` was fine. Don't call `edit_file` again for that change") and smoked again (`e4b/results/e4b-k24b-smoke`, `build/smoke-k24b.txt`, 6 hard tasks): 0/6, output per call 502 against 529-535 for e4b-k11/k12 on the same tasks, one trigger (rich_3278), again not followed. Only 6 task runs in 16 Kaggle runs failed while stuck in broken edits, so the line is worth under half a task per 40 at best. The k22 description that follows is kept for history.
- **Before that (2026-11-08):** 31B, k22 (submitted as #14): a `SequentialAgent` of a read-only `locator` (`run_command` + `read_file`, `thinking_budget` 1,024, `prompts/locator.md`) that writes a report restating the issue (ISSUE / FILE / CODE / CAUSE / FIX / TEST), then a `fixer` with `include_contents: none` that sees only that report and its own steps. The fixer is k13's agent (`prompts/fixer.md` = k13's `system.md` plus one sentence saying the task message is the locator's report). Both share the 28 calls and 8 minutes. The lines below describe the single-agent k13 config that the fixer is built from.
  - Tools: `run_command`, `read_file`, `edit_file`, `get_status`, `submit_patch`. No `write_file`, no graph tools, no code_analyzer sub-agent.
  - `include_thoughts: true`. #13 tried `false` (run `k19`) and ran past 12 h, so `submission/` went back to k13's files (commit 6c0710d) on 2026-11-07.
  - `max_output_tokens` 8192, `thinking_budget` 4096; temperature 0.2 (1.0 until #8, 0.2 for #9 and #10, 1.0 for #11, 0.2 again for #12), top_p 0.95, top_k 64.
  - `system.md` was rewritten on 2026-10-20 from Codex (GPT-6.1-Sol) and opencode's open-model prompts (686 tokens, was 1,056); local notes in `docs/prompt-research.md` (not in git).
    - On 2026-10-21 it gained a call plan (edit by call 12, no new exploration after call 20) and a line saying the graph tools are unavailable.
    - On 2026-10-23 it gained two rules from the k1 traces: read about 150 lines at a time without re-reading, and fix from the code after two failed repro tries (run `k2`, see "Results").
    - On 2026-10-24 it gained a "# Thinking" section asking for short notes instead of sentences (run `k7`). Gemma's thinking didn't change (see the fourth round in "Results"); it stayed in because k7 was the run submitted as #6. Removed again on 2026-10-25 for #7, which is k2's prompt exactly apart from the call plan's header ("8 minutes").
    - On 2026-10-27 the workflow's Reproduce step was removed (run `k11`, submitted as #8). Gemma still reproduced on its own (see the seventh round in "Results").
    - On 2026-10-28 it was simplified toward the public recipe (run `k13`, submitted as #9 without a 31B run; GPU quota was out): `git grep -n ... | head -20` instead of `grep -rn`, "search only inside `/workspace`: all dependencies are installed", tests found with `git ls-files | grep -i test | grep name` (covers colocated `*_test.py`), a `python -m unittest` fallback. Dropped: the graph-tools line (the harness lists those tools in the task message only when they're registered, so it pointed at nothing), the "Autonomy and persistence" section (3 lines kept), the 150-line read rule ("don't re-read" kept) and the backslash examples in the escaping rule. Temperature went to 0.2 in the same change.
    - On 2026-10-30 it gained the verify-and-submit rules of the prompt family behind the public 0.22/0.24 draws (run `k14`, submitted as #10 without a 31B run): a "How you are graded" section (a correct diff scores even if the local check is red; never conclude the code is already correct), "one check, one repair" then submit even if red, a contract step before any tool call, one `git grep` on the most specific name, reads up to about 120 lines, a reason on the call-12 rule, and submit when `get_status` shows under 90 s (see "Added 2026-10-30"). Temperature stayed 0.2 so the draw tests the prompt alone.
    - On 2026-11-01 it went back to k13's prompt, dropping k14's rules, with the call plan moved to 32 calls and "explore nothing new" after call 24 (run `k16`, submitted as #11; see the tenth round in "Results").
    - On 2026-11-03 `submission/` went back to #9's files exactly (commit 6c0710d, 28 calls, temperature 0.2), submitted as #12 for a second draw of the same config.
    - On 2026-11-06 the prompt stayed k13's; only `include_thoughts` went to `false` (run `k19`, submitted as #13). It ran past 12 h; reverted on 2026-11-07.
    - Earlier versions are in `docs/prompts/`.
  - `eval_config.yaml`: 8 min, 28 tool calls (32 for #11 only), 80 turns, 240 s per command (since #7). It was 8 min for #3 and #4, which failed on the scorer's side, then 6 min for #5 and #6; see "Kaggle submissions".
  - Calling a tool that isn't registered is safe: swegemma's `on_tool_error_callback` returns the error to the model instead of crashing the task.

## How a task runs (things that silently cost points)

- **The patch is `git diff` of `/workspace` against a baseline commit,** taken when `submit_patch` is called or when the agent stops.
  - Any new file left in `/workspace` ends up in the patch, so scratch and repro scripts must go in `/tmp`.
  - **The prompt rule alone doesn't stop it:** 50 of 136 non-empty patches in k1-k3 and k7-k9 added a scratch file (`reproduce_issue.py`, `mod1.py`, `models.py`, ...), written with `cat <<EOF > reproduce_issue.py` in the working directory. Those patches resolved 32% against 57% for clean ones (partly because struggling tasks write more scripts). On hidden repos a root-level `models.py` or `main.py` could also shadow imports.
- **Edits to test files and runner config are stripped from the patch.**
  - This covers `test_*.py`, `*_test.py`, anything under `tests/`, `conftest.py`, `pytest.ini`, `pyproject.toml`, `setup.cfg`, `tox.ini`, and `*.pth`.
  - The agent must fix library code.
- **`submit_patch` ends the episode.** Call it last, after verifying.
- **The model sees every tool result JSON-escaped once** (corrected 2026-11-13 from captured requests; it was believed twice). The tool returns a JSON string, and the `tool` message carries that string as-is.
  - So `if "." in host:` reaches the model as `if \".\" in host:`, and newlines as `\n`. Its own tool-call arguments are rendered raw.
  - Small models copy the escapes into `edit_file`'s `old_string`, which then never matches. It also costs extra tokens per file read.
  - This is the scorer's code path too, not a local artifact.
- **Long `edit_file`/`write_file` calls can be truncated** if thinking plus the call hits `max_output_tokens`, which breaks the tool call. Prefer small, incremental edits.
- **A read-only sub-agent wrapped as `agent_tool` with `skip_summarization: true`** keeps file-reading noise out of the main agent's context. The starter kit does this.

## Repo layout

| Path | What it is | In git? |
|---|---|---|
| `submission/` | The agent we submit | yes |
| `env/setup_venv.sh` | Builds `.venv` (Python 3.12) from the competition wheelhouse | yes |
| `env/overrides.txt` | Version pins that make the wheelhouse resolve together | yes |
| `env/requirements.txt` | Extra libraries the starter notebook expects (kaggle, litellm, pandas, ...) | yes |
| `scripts/serve_local.sh` | Serves a competition model locally on an 8 GB GPU | yes |
| `scripts/build_sandbox.sh` | Builds the `swebench-sandbox:latest` Docker image | yes |
| `scripts/build_test_wheels.sh` | Builds `data/wheels-local` (competition test wheels + the missing ones) | yes |
| `scripts/local_grader.py` | Local-only fix-ups that make 104 public tasks gradeable | yes |
| `scripts/gold_check.py` | Grades each task's gold (or empty) patch, no model needed | yes |
| `scripts/run_eval.py` | The local scoreboard: runs `submission/` on a task list | yes |
| `scripts/summarize.py` | Per-task table and totals for a results dir | yes |
| `scripts/status.py` | Progress of every run (done/total, resolved, ETA) | yes |
| `scripts/kaggle_push.py`, `scripts/kaggle_eval_kernel.py` | Run `submission/` on public tasks in a private Kaggle notebook (4x L4) | yes |
| `scripts/grade_patches.py` | Grade another run's patches (e.g. from Kaggle) in our Docker sandbox | yes |
| `scripts/leak_stats.py` | Per-run leak counts for Kaggle or local runs: stray files in patches, SyntaxErrors, `edit_file` failures, `read_file` misuse, hygiene commands | yes |
| `scripts/dashboard.py`, `scripts/dashboard.html` | Live web view of local runs at http://127.0.0.1:8765: progress, the current task's transcript, per-task outcomes side by side, leak counts, vLLM tokens/s, GPU, latest Kaggle submission | yes |
| `scripts/kaggle_live.py`, `scripts/kaggle_live.html` | Live web view of Kaggle notebook runs at http://127.0.0.1:8766 (`kaggle_live.py k34f k35c2`): status, quota, the running task's live transcript and per-task Phase 1 / tools / patch from the notebook's live log stream, compared with the same tasks in k11-k26; real solves once graded locally. `--gstyle k25 k35c2` follows the `pit-crew-gs-<run>` kernels on the 26 Google-style tasks (no baseline; graded results from `results/kaggle-gs-<run>/results`) | yes |
| `scripts/replay_edits.py` | Re-applies each failed task run's `edit_file` calls from Kaggle traces and grades every intermediate tree in Docker (does the agent break fixes that were right?) | yes |
| `scripts/plot_scores.py` | Draws `docs/img/scores-{light,dark}.png` from `docs/data/submissions.csv` (`uv run --no-project --with matplotlib python scripts/plot_scores.py`) | yes |
| `scripts/make_dummy_lora.py` | Writes a zero LoRA adapter (output unchanged) shaped from a checkpoint's headers, to time LoRA serving | yes |
| `docs/prompt-research.md` | Local notes: what other coding agents put in their system prompts | no |
| `docs/research-2026-10-24-small-model-techniques.md` | Web research: how prompts, tool design, and tool-call efficiency move small-model agents, with sources (`.html` twin is the scannable view) | yes |
| `docs/research-2026-10-25-gemma4-competition-and-improvements.html` | Research: Gemma 4 docs, the competition and forum, the k1-k9 rounds, where points leak, and a ranked fix list (Tier 1 became run `k10`) | yes |
| `docs/research-2026-10-25-top-teams-and-model-class.md` | Research: how the 0.22-0.24 teams score (same public recipe, more draws), repeated-draw statistics, and Gemma 4 31B against other ~30B models (`.html` twin has the charts) | yes |
| `docs/research-2026-11-07-gemma-accuracy-levers.md` | Research after k20/k21: papers, forum and traces mapped to what a submission can change; ranked ideas (fresh-context fixer via `include_contents: none`, `edit_file` argument order, measuring overwritten correct edits, thinking 2,048) | yes |
| `docs/research-2026-11-11-solve-more.html` | Research (2026-11-11): what could raise the solve rate (prompt, tools, tool calls, structure, LoRA, draws), with charts; helper notes, scripts and two prototype submissions in `archive/research_notes/2026-11-11-solve-more/` | yes |
| `reports/Pit crew gains flaws and pathways.md` | Research (2026-10-27): why #7 scored 0.15, flaws in how we test, and ranked pathways; built from the notes in `archive/research_notes/Pit crew gains flaws and pathways/` (time cap, testing audit, failure anatomy, forum and notebooks) | yes |
| `docs/prompts/` | Earlier `system.md` versions (starter, v3, v5) for reference | yes |
| `docs/data/submissions.csv`, `docs/img/` | Every Kaggle submission's public and private score, and the README chart | yes |
| `eval/sound.txt`, `eval/dev.txt`, `eval/kaggle40.txt`, `eval/kaggle25.txt` | The 104 gradeable tasks, a 24-task dev set drawn from them, the dev set plus 16 more for Kaggle runs, and 25 of those 40 for quicker Kaggle A/B runs (see "Results") | yes |
| `results/`, `logs/` | Run outputs and server logs (`results/anatomy/`: the 2026-11-08 failure anatomy) | no |
| `build/` | Kernel and dataset folders built for Kaggle | no |
| `e4b/` | All E4B work, kept apart from the 31B work: fine-tuning code (`e4b/train/`), its scripts and build files, E4B runs and headroom/RS results (`e4b/results/`), training data, adapters and training-only models (`e4b/data/`), research notes. Scripts run from the repo root; code finds its data through `E4B = ROOT / 'e4b'`. See `e4b/README.md` | code yes, data/results/build no |
| `tools/vllm_ple_offload/` | Local-only vLLM plugin that makes that possible (see below) | yes |
| `stuff-from-kaggle/` | The starter notebook (`getting-started-gemma-4-developer-agent.ipynb`) and the competition zip | no (organisers' material) |
| `archive/` | Working notes: `research_notes/` (helper-agent rounds, trace dumps, intel) and `GLM-Research/` | no (local only since 2026-12-05) |
| `data/competition/` | Unzipped competition data: `tasks.jsonl` (129 public tasks), `snapshots/`, `graphs/`, `embeddings/`, `docker/`, `wheels/`, `sample_submission/`, `HARNESS_README.md` | no |
| `data/wheelhouse/` | The 41 competition wheels (swegemma, adk-submission, vLLM, ...) | no |
| `data/models/<model>/` | Downloaded model weights | no |
| `data/wheels-local/` | Built by `scripts/build_test_wheels.sh` | no |
| `.venv/` | Built by `env/setup_venv.sh` | no |

## Setup from a fresh clone

Needs: Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), and the Kaggle CLI with credentials (`~/.kaggle/kaggle.json` or `~/.kaggle/credentials.json`). You must have joined the competition on Kaggle.

```bash
# 1. Competition data (~21 GB)
kaggle competitions download -c gemma-4-developer-agent -p stuff-from-kaggle
unzip stuff-from-kaggle/gemma-4-developer-agent.zip -d data/competition

# 2. Wheelhouse (~0.8 GB)
kaggle datasets download metric/gemma-4-developer-agent-wheelhouse -p data/wheelhouse --unzip

# 3. A model, e.g. E2B (~8 GB)
kaggle models instances versions download google/gemma-4/other/gemma-4-e2b-it-qat-w4a16-ct/2 \
  -p data/models/gemma-4-e2b-it-qat-w4a16-ct --untar

# 4. Python environment
./env/setup_venv.sh
```

- **Why the overrides file exists:** Kaggle installs the wheelhouse with `pip --no-deps`, so the wheels' declared dependencies conflict with each other (starlette, transformers vs xgrammar, opentelemetry). `env/overrides.txt` pins the wheelhouse versions so uv can resolve them anyway.
- **Unquantized weights for LoRA training** are a separate Kaggle model instance: `google/gemma-4/transformers/gemma-4-e2b-it` (about 10 GB).

## Running the model locally

```bash
./scripts/serve_local.sh                 # defaults to gemma-4-e2b-it-qat-w4a16-ct
./scripts/serve_local.sh <model-folder>  # any folder under data/models/
./scripts/serve_local.sh <model-folder> --enable-lora --lora-modules dummy=/tmp/dummy  # extra args go to vllm serve
```

- **What you get:** an OpenAI-compatible API at `http://127.0.0.1:8000/v1`, with the scorer's 32k context and its `gemma4` tool-call and reasoning parsers.
- **Same vLLM flags as the scorer's launcher** (`adk_submission.VllmServer`), including `--reasoning-config`.
  - Without `--reasoning-config`, every request with a `thinking_budget` is rejected.
- **Measured on an RTX 5060 8 GB with E2B:**
  - 2.3 GiB of weights on the GPU, room for about 134k tokens of KV cache.
  - About 40-60 tokens/s decoding for one request. Probably 2-3x slower than the scorer (a guess, not measured).
  - Tool calls parse correctly, and a 30k-token prompt was recalled correctly.
- **E4B also fits** (`./scripts/serve_local.sh gemma-4-e4b-it-qat-w4a16-ct`): 3.9 GiB on the GPU, 24k tokens of KV cache (3.7 full-length requests thanks to sliding-window layers), about 39 tokens/s.
- **Why the plugin exists:** Gemma 4 E-models carry a 4.4 GiB bf16 per-layer-embedding (PLE) table that stock vLLM puts on the GPU, which overflows 8 GB.
  - `tools/vllm_ple_offload` (installed by `setup_venv.sh`, auto-loaded through vLLM's `vllm.general_plugins` entry point) keeps that table in CPU RAM.
  - The numbers are identical. It requires `--enforce-eager`.
- **The plugin is local-only.** The Kaggle scorer runs stock vLLM. Never assume it exists there, and never put anything that depends on it in `submission/`.
  - Disable it with `PLE_OFFLOAD=0`.

## Validating and packaging a submission

```bash
.venv/bin/python -c "from adk_submission import validate_directory; validate_directory('submission')"
.venv/bin/python -c "import zipfile, pathlib; r = pathlib.Path('submission'); z = zipfile.ZipFile('submission.zip', 'w', zipfile.ZIP_DEFLATED); [z.write(f, f.relative_to(r)) for f in sorted(r.rglob('*')) if f.is_file()]; z.close()"
# -> submission.zip with agent.yaml at the archive root and no directory entries (zip isn't installed here)
```

- The getting-started notebook also checks for symlinks, the 3 GiB size limit, and allowed extensions before zipping. Do the same.
- **Zip without directory entries (`zip -D`).** A team reported on 2026-10-24 (topic 752282) that zips with directory entries fail about an hour into scoring. The starter's `shutil.make_archive` writes them, and our #5 and #6 both scored with them, so this is unconfirmed, but writing files only costs nothing.
- `submission.zip` is gitignored. Never commit it.

## Local evaluation (the scoreboard)

One-time setup (needs Docker; on this machine the user is in the `docker` group, but a shell started
before that needs `newgrp docker`, e.g. `echo '<command>' | newgrp docker`):

```bash
./scripts/build_sandbox.sh        # swebench-sandbox:latest, same Dockerfile as the scorer's sandbox
./scripts/build_test_wheels.sh    # data/wheels-local
```

Run (with `./scripts/serve_local.sh` running):

```bash
.venv/bin/python scripts/run_eval.py --name <run> --tasks-file eval/dev.txt \
  [--model gemma-4-e4b-it-qat-w4a16-ct] [--max-time-minutes 5 --max-tool-calls 40 --max-turns 80] \
  [--time-scale 2] [--concurrency 2]
.venv/bin/python scripts/summarize.py results/<run> [results/<other-run> ...]
.venv/bin/python scripts/status.py                 # progress of all runs; add names to filter
.venv/bin/python scripts/dashboard.py <run> [<run> ...] [--ref k2]   # live view at http://127.0.0.1:8765; --ref adds a Kaggle run's leak counts
```

- **Use `run_eval.py`, not `swegemma eval`.** The CLI ignores `eval_config.yaml`, skips the scorer's context-cache and compaction settings, and builds a model registry without `adk_submission`'s litellm reasoning patch. `run_eval.py` copies the getting-started notebook's setup.
- **`--model` runs the submission on another model** (copied to `results/<run>/submission` with every `model:` swapped), so the 12B submission can be tested on the E4B served locally.
- **Budget flags override `eval_config.yaml`** without editing `submission/`. `--time-scale` multiplies the time budget to make up for our slower GPU.
- **Outputs in `results/<run>/`:** `task_results.jsonl`, `patches/`, `test_outputs/` (pytest logs), `traces/` (every step with tokens), `logs/` (readable transcripts), `run.json` (budgets used).
- **Setup + grading costs about 6 s per task locally,** so nearly the whole per-task budget goes to the agent.
- **What makes the public tasks gradeable** (measured with `scripts/gold_check.py`, gold patch):
  - Stock harness: 43/129. The shipped wheels lack `typing_inspection`, `dirty_equals`, `inline_snapshot`, `attrs`, `python-multipart`, `ujson`, `orjson`, `email-validator`; `build_test_wheels.sh` adds them.
  - swegemma injects the newest wheel of every package (e.g. Starlette 1.6.0 into 2024 FastAPI) and the repo's own wheel shadows the workspace. `local_grader.py` pins each declared requirement to the newest shipped wheel that satisfies it, and removes the repo's own wheel.
  - swegemma never injects `pytest_httpbin` (hard-coded skip list); `local_grader.py` adds it for requests.
  - Result: 106/129 pass with the gold patch. Two of those (`fastapi_14077`, `fastapi_14851`) also pass with an empty patch, leaving **104 sound tasks** (`eval/sound.txt`): fastapi 60, rich 39, requests 4, httpx 1.
  - The rest fail for reasons we can't fix offline: tests that need the network, Python 3.13 behaviour changes, pygments version drift.
- **swegemma caches unpacked wheels in `$TMPDIR/swegemma_sp_cache_v8` without keying on the wheels dir.** Our scripts use `/tmp/pit-crew-<wheels dir name>`; delete it after rebuilding wheels.
- **`litellm` is pinned to 1.102.4** in `env/requirements.txt`. Newer versions import `mcp>=2` APIs, but `google-adk` needs `mcp<2`, and every model call fails.

## Kaggle notebook runs (31B on the scorer's GPUs)

Our GPU can't run 31B, so we run it in a private Kaggle notebook and grade the patches here.

```bash
.venv/bin/python scripts/kaggle_push.py --name <run> --tasks-file eval/kaggle40.txt [--budget-hours 6]
kaggle kernels status woonerv/pit-crew-eval-<run>
kaggle kernels logs woonerv/pit-crew-eval-<run>        # live progress, one line per task
kaggle kernels output woonerv/pit-crew-eval-<run> -p results/kaggle-<run>
.venv/bin/python scripts/grade_patches.py results/kaggle-<run>/results
.venv/bin/python scripts/summarize.py results/kaggle-<run>/results
```

- **What it runs:** the getting-started notebook's setup (wheelhouse, `VllmServer`, `EvalConfig`) with our submission's files embedded in the kernel, tasks one at a time like the scorer.
  - Machine shape `NvidiaL4` is 4x L4 (tp=4). The kernel pins the starter's Docker image, since the wheelhouse is built for its Python 3.12.
  - **4x L4 costs about 2 quota hours per wall-clock hour.** A 40-task run takes about 3.7 h and used about 8 of the 30 h weekly GPU quota (`kaggle quota`).
- **The CLI doesn't always refresh its login.** `~/.kaggle/credentials.json` holds an OAuth access token that lasts about 12 h. On 2026-10-24 it expired and every `kaggle` command failed with "Authentication required" (or "Permission 'kernels.get' was denied"). Refresh it with `.venv/bin/python -c "from kagglesdk import KaggleClient; from kagglesdk.kaggle_creds import KaggleCredentials; c = KaggleClient(); cr = KaggleCredentials.load(c); cr.refresh_access_token(); cr.save()"`.
- **`kaggle kernels logs` can return nothing for a running session.** On 2026-10-27 it stayed empty for over 80 min of k11 while the notebook page showed tasks running. Check the page before assuming a run is stuck; `kaggle quota` falling at about 2 h per hour shows the GPUs are allocated, not that the script started. **The live log does exist (found 2026-11-24):** `KaggleApi().kernels_logs_stream('owner/slug')` streams it over SSE while the session runs (replaying from the start; text arrives latin-1-decoded, re-decode as UTF-8). `kaggle kernels logs` without `--follow` returns nothing until the session ends.
- **Grade locally, not on Kaggle.** Notebooks have no Docker, so the run uses the subprocess sandbox, where tests lack dependencies. `grade_patches.py` replays the patches through our Docker grader and keeps Kaggle's verdicts as `kaggle_resolved`.
- **Test wheels:** `data/wheels-local` is uploaded once as the private dataset `woonerv/pit-crew-wheels-local`, so the agent's own test runs work more often. Re-upload with `kaggle datasets version` after rebuilding it.
- **`--dummy-lora-rank R`** adds `adapter: dummy` to the root agent and has the kernel build a zero rank-R adapter from the 31B's own weight shapes (`scripts/make_dummy_lora.py`; too big to embed in the kernel). It times what serving a LoRA costs without training one.
- **Extra outputs:** `timing.jsonl` (Phase 1 seconds per task: setup + agent, the part the 12 h covers) and `run.json` (vLLM startup time, GPUs, budgets).
- **The kernel pre-reads the weights before starting vLLM,** with 16 threads, and gives vLLM 60 min to start.
  - Without it (v1, 2026-10-22), vLLM read the 31B weights so slowly that it sat at "Loading safetensors checkpoint shards: 0/1" for 18 min and hit the 1,200 s limit: the scorer's `ServerStartupError`.
  - With it (v2): 23.3 GB in 363 s (64 MB/s), then vLLM was up in 304 s.
  - **Kaggle's disk speed varies by day.** On 2026-10-23 the same pre-read took 22-34 s and sandbox setup 4 s per task, against 363 s and 40 s on 2026-10-22. Compare agent time (Phase 1 minus setup) across days, not Phase 1.

### Results (31B, `eval/kaggle40.txt`, graded locally)

| Run | Config | Resolved | Dev 24 | Mean Phase 1 per task |
|---|---|---|---|---|
| `k1` (2026-10-22) | commit 89f7118: 6 min / 28 calls / 240 s, temp 1.0 | 17/40 | 10/24 | 306 s |

- **31B solves 10/24 dev tasks where E4B solved 3/24** with the same prompt.
- **Public tasks overstate the hidden score.** fastapi and rich are public repos the model may have seen; the hidden tasks come from private repos (LB top 0.24).
- **Kaggle's own sandbox graded only 8 of the 17** as resolved, since its tests lack dependencies. Always grade locally.
- **The call cap binds more than the time cap:** 15/40 tasks used all 28 calls (3 of them solved), 6 hit 6 min.
- **9/40 patches were empty.** The first edit came at call 12 (median) and after call 12 in 16 of the 34 tasks that edited, so the call plan is often ignored.
  - Some tasks spend the budget re-reading the same file in small windows (`fastapi_14306`: 28 calls, no edit).
- **Where the calls go (k1 traces):**
  - 130 of 337 `read_file` calls re-read lines the agent had already read, and 132 read under 50 lines. The prompt said "read only the lines you need".
  - The tasks that never edited spent their calls rewriting repro scripts in `/tmp` (up to 10 times) or paging through one file.
  - Tasks with a first edit by call 12 solved 12/18; later edits solved 5/16. Easier tasks get edited sooner, so this is partly task difficulty.
  - 15 `read_file` calls failed because the model put the line range inside `filepath`.
- **Time goes to generation, not to long thinking:** 31B decodes about 34 tokens/s, and generation was about 2.4 of the run's 3.4 h. Only 7 of 1,000 model calls hit the 4,096-token thinking budget (median output 130 tokens). Sandbox setup in the notebook took 23-64 s per task.
  - **Most of that is thinking prose** (k1 + k2 traces, 65 tasks, measured 2026-10-24): about 7,600-8,100 output tokens per task, 81-83% of them thought text rather than tool arguments. Decoding is about 85% of agent time (latency ≈ 3 s + 28 ms per output token; prompt length adds nothing, thanks to the prefix cache). So thinking is about two thirds of agent time.
  - **Thoughts stay in the history:** with `include_thoughts: true`, `adk_submission`'s litellm patch sends earlier thoughts back on every call (Gemma 4's docs require this between tool calls). They help fill the context: 54 of 65 tasks crossed the 14,336-token threshold and were compacted (69 times), and each compaction adds about 22 s.
- **12 h check:** 306 s per task means about 10.2 h for 120 tasks, plus vLLM startup. That fits, but with only about 1.5 h to spare. An 8 min cap would not.

A/B runs on `eval/kaggle25.txt` (2026-10-23): 15 tasks k1 failed while wasting calls, plus 10 it solved. Both runs ran at the same time; k1's numbers are for the same 25 tasks.

| Run | Change vs k1 | Resolved | Agent s per task | Re-reads | Reads under 50 lines | Empty patches |
|---|---|---|---|---|---|---|
| `k1` | (baseline) | 10/25 | 295 | 103 | 103 | 9 |
| `k2` | prompt: read ~150 lines at a time without re-reading; fix from the code after two failed repro tries | 10/25 | 278 | 76 | 73 | 3 |
| `k3` | temperature 0.2 (the public 0.18/0.24 configs' value), k1's prompt | 9/25 | 275 | 72 | 85 | 4 |

- **Neither change moved the solve count.** k2 gained 2 tasks and lost 2; k3 gained 2 and lost 3. That is run-to-run noise.
- **k2 wasted fewer calls, but k3 did too without the prompt change,** so the drop can't be credited to the prompt. Agent time fell about 6% in both.

Second round (2026-10-23 evening): bigger changes, each on k2's files. The 1.9 h `--budget-hours` cut both runs at 24 tasks, so all rows count the 24 tasks every run finished (`rich_4076` left out).

| Run | Change vs k2 | Resolved (24) | Agent s per task | Empty patches |
|---|---|---|---|---|
| `k1` | (k1's prompt) | 10 | 296 | 8 |
| `k2` | (baseline for this round) | 10 | 274 | 3 |
| `k3` | temperature 0.2 | 9 | 277 | 4 |
| `k4` | minimal ~300-token prompt (Anthropic / Codex / mini-SWE-agent style): no call plan, no rules beyond escaping, tests and `/tmp` | 7 | 265 | 8 |
| `k5` | + `search_similar_code` and `get_code_neighbors`, with one prompt line saying what they do | 5 | 275 | 5 |
| `k6b` | + a read-only `code_analyzer` sub-agent (`agent_tool`, `run_command` + `read_file`) that the prompt calls first to report file, lines, current code and root cause | 5 of 19 (k2: 8 of the same 19) | 331 | 8 of 19 |

- **`k6b`: k2 + a read-only `code_analyzer` sub-agent** (`agent_tool`, `run_command` + `read_file`, asked to report file, lines, current code, root cause and test file). It finished only 19 tasks in 1.9 h. On those 19: k2 8, k1 8, k3 7, k4 6, **k6b 5**, k5 4.
  - The root agent called it in all 19 tasks. In some it ran up to about 3 min and used up to 12 calls of the shared 28, so k6b timed out in 7 of 19 and left 8 empty patches (k2: 4 and 1).
  - A sub-agent costs time the 6 min budget doesn't have.
- **The minimal prompt did worse,** and empty patches went back up to 8. The call plan and "never finish without a non-empty patch" lines seem to earn their tokens.
- **The analyzer sub-agent (k6b) was worse and slower.** The main agent called it once per task, but its search plus the main agent's own re-reading used most of the 28 calls: 22 edits in 19 tasks, 7 timeouts, 8 empty patches. Tasks took about 55 s longer, so the 1.9 h cap stopped it at 19 tasks; at that pace 120 tasks would not fit in 12 h.
- **k5 barely used the graph tools:** 3 calls in 24 tasks. Its drop to 5 came on tasks where it never called them, so it is noise or the longer prompt, not the tools. The tools themselves are still untested.
- **Most of the 24 tasks are coin flips.** Across k1-k5, 3 tasks were solved every time, 11 never, and the other 10 flipped between runs. So a score on this set is about 3 plus a coin toss on 10 tasks: a near-identical agent (k5) landed 5 below k2. Only a gain of about 5 or more means anything; smaller changes need more tasks or repeat runs.

Third round (2026-10-24): the public 0.24 notebook's files, unchanged (`honghanhhh/gemma-4-baseline-lb-0-24`; local copy in `build/lb024-submission`, not in git). It uses temperature 0.2, an 8 min cap, write_file plus the graph tools (banned in its prompt), and a 1,157-word procedural prompt (ours: 538 words).

| Run | Config | Resolved (25) | Phase 1 s per task | Empty patches |
|---|---|---|---|---|
| `k2` | ours | 10 | 282 | 3 |
| `lb024` | public 0.24 notebook, 8 min | 9 | 319 | 6 |

- **The 0.24 config is no better than ours on our tasks.** It solved the same 3 tasks every run solves, none of the 11 that no run solves, and 6 of the 10 that flip (k1-k3 got 9-10 in total).
  - So its 0.24 against our 0.12 is leaderboard noise (identical files score 7-13 of 58), or a gain only on private-repo tasks that our public tasks can't show.
- **It is 13% slower:** 319 s per task against 282 s. That is about 10.6 h for 120 tasks, on a day when Kaggle's disk was fast.
- **Kaggle's own sandbox graded only 5 of its 9.**

Fourth round (2026-10-24): can a prompt make Gemma think tersely, and do cheaper calls buy more calls? Both runs used k2's files plus a "# Thinking" section: "Your thinking takes most of the 6 minutes, so keep it short", "Think in short notes, not full sentences: facts, file:line, next action. Drop filler words", with one example and "Don't restate the issue or repeat what a tool result already shows."

| Run | Change vs k2 | Resolved (25) | Agent s per task | Tool calls per task | s per model call | Thought chars per call | Hit call cap | Hit 6 min |
|---|---|---|---|---|---|---|---|---|
| `k2` | (baseline) | 10 | 285 | 21.9 | 11.9 | 923 | 11 | 9 |
| `k7` | + terse-thinking section | 12 | 291 | 21.5 | 12.2 | 902 | 7 | 10 |
| `k8` | + terse-thinking section, 40 calls (call plan: nothing new after call 30) | 10 | 316 | 27.0 | 11.0 | 764 | 2 | 15 |
| `k9` | `thinking_budget` 1,024 (was 4,096), k2's prompt | 7 | 262 | 23.8 | 9.5 | 717 | 11 | 3 |

- **Gemma ignored the terse-thinking instruction.** k7's thoughts are as long as k2's (902 vs 923 chars per call), with the same 11 words per sentence and filler ("Wait", "Let me", "Actually") in 76% of them (k2: 78%). This matches ReasonIF (reasoning models follow instructions about their reasoning under 25% of the time); Google's own "LOW thinking" instruction claims only about 20%.
- **k7's 12 against 10 is noise:** its 2 extra solves (`fastapi_14458`, `requests_7427`) are coin-flip tasks that k1 or k3 also solved.
- **40 calls just moved the limit to the clock:** k8 hit the call cap in 2 tasks but the 6 min cap in 15 (k2: 9), solved the same 10, and took 31 s more per task (316 s is about 10.5 h of agent time for 120 tasks). Its shorter thoughts per call came from more, smaller calls; output per task rose (8,721 tokens vs 8,074).
- **A hard cap does shorten thinking, but costs solves (k9).** vLLM enforced `thinking_budget: 1024` (longest thought about 1,500 tokens against k2's 5,800), and calls got 20% faster (9.5 s vs 11.9 s). But k9 solved 7: it lost `fastapi_5624`, `rich_3278` and `rich_3718`, which every other run (k1-k3, k7, k8) solved, and left 6 empty patches (k2: 3).
  - The long thoughts the cap cut were the ones doing the work. In `fastapi_5624` three capped thoughts in a row ended without a tool call (about 30 s each), and the task timed out with no edit.
  - The cap also broke tool calls: 25 of k9's `edit_file` calls arrived without `old_string` (k2: 0, k7: 8, k8: 4). The model wrote the argument with JSON-style `"` and `\n` escapes, which the gemma4 tool-call parser can't split, so the string landed in the wrong field.
  - Estimated beforehand from the k1/k2/k7 traces: 1,024 trims about 24% of thought tokens (19% of all output) by truncating the 5.6% of calls that think longer; 2,048 would trim about 10% (2.2% of calls). 2,048 is untested; at most about 7% of agent time to gain.

Fifth round (2026-10-24 evening): `k10` = k2 with the "# Thinking" section dropped and the leak fixes from `docs/research-2026-10-25-gemma4-competition-and-improvements.html` (Tier 1): one batched grep and an exact `read_file` argument example; repro as one heredoc script in `/tmp` instead of `python -c`; `py_compile` plus the repro after each edit; tests found with `find . -name "*test*.py"` (covers colocated `*_test.py`) and run as `python -m pytest <file> -x -q -k`; fix every parallel implementation (sync/async, Client/AsyncClient, overloads, `__all__`); match indentation; after two failed edits, edit with a Python heredoc that asserts the old text is unique; `git status --short` before `submit_patch`. Measured with `scripts/leak_stats.py` (stray-file patches, SyntaxErrors, edit failures, `read_file` misuse) against k2/k7.

| Run | Resolved (25) | Patches with stray files | Repro SyntaxErrors | `read_file` range in `filepath` | `edit_file` ok / failed | Empty patches | Agent s per task |
|---|---|---|---|---|---|---|---|
| `k2` | 10 | 10 of 22 | 8 | 3 | 32 / 10 | 3 | 285 |
| `k7` | 12 | 7 of 21 | 13 | 4 | 43 / 15 | 4 | 291 |
| `k10` | 11 | **0 of 18** | **2** | **22** | 31 / 15 | 7 | 312 |

- **The hygiene rules worked:** no patch carried a scratch file, and repro scripts stopped failing to parse. Scripts now go to `/tmp` via the heredoc example; only 4 tasks ran `git status`, so the example did most of it.
- **The `read_file` example backfired:** writing it as JSON (`{"filepath": "pkg/mod.py", "start_line": 120, ...}`) made the model put the range inside `filepath` 22 times (`"rich/table.py`,start_line:850,end_line:920"`, with a stray backtick), against 3-4 with k2's plain "(`start_line`/`end_line`)". Don't show tool arguments as JSON in the prompt.
- **Unclear: more timeouts with no edit.** 5 tasks hit 6 min without editing (7 empty patches in all), including `rich_3063` and `rich_3278`, which k2 and k7 solved; in `rich_3278` the agent rewrote a 46-49-line repro script five times. Agent time rose 27 s per task (output per call +11%). One run can't separate this from noise.
- **Ignored:** `py_compile` was never run (0 calls). The edit-by-script fallback was used 5 times.

Sixth round (2026-10-25, local, free): `k10b` = k10 with the `read_file` wording back to k2's "(`start_line`/`end_line`)", repro scripts "under 15 lines" and "after two runs that don't reproduce it, fix it from the code", and `py_compile` dropped. To save Kaggle GPU quota (7.7 h left until 2026-10-31), it ran on **E4B on the local 5060** (`run_eval.py --model gemma-4-e4b-it-qat-w4a16-ct`, `eval/kaggle25.txt`, 6 min / 28 calls, both runs at once), against k2's files (`build/k2-submission`, the #5 zip).

| Run (E4B, local) | Resolved (25) | Empty patches | Tasks with no successful edit | Timeouts (no edit) | `edit_file` ok / failed | Repro SyntaxErrors | `read_file` range in `filepath` | Calls per task | Agent s per task |
|---|---|---|---|---|---|---|---|---|---|
| `e4b-k2` | 1 | 3 | 3 | 7 (2) | 35 / 34 | 1 | 0 | 9.8 | 293 |
| `e4b-k10b` | 1 | **0** | **0** | 7 (0) | 39 / 29 | 3 | 0 | 12.4 | 298 |

- **E4B solves almost nothing at 6 min** (only `requests_7315`, in both runs), so this round says nothing about solve rates; it only compares behaviour.
- **k10b got an edit in on every task** (k2's files: 3 tasks with none) and no task timed out without editing. `read_file` misuse stayed at 0, so the k10 regression came from the JSON example, which k10b drops.
- **E4B's main waste is `edit_file` misses:** 26-32 "no match" failures per run, about 4 in 10 edits, against 3-6 on 31B. That is the double-escaping problem (see "How a task runs").
- **k10b's 3 SyntaxErrors were the edit-by-script fallback written as `python -c '...'`** instead of the heredoc the prompt shows, so the quoting broke.
- `leak_stats.py` now skips SyntaxErrors in pytest output (7 of k10b's first count); the Kaggle runs' counts are unchanged.

Seventh round (2026-10-27, 31B on Kaggle, all 40 tasks of `eval/kaggle40.txt`; 25-task runs are too small to read): `k11` = #7's files (8 min / 28 calls) with the workflow's Reproduce step removed, and Verify cut to running the covering test file (no "rerun your reproduction"). Files in `build/k11-submission/`. Repro commands count `python -c` and scripts written to or run from `/tmp`.

| Run | Config | Resolved (40) | Dev 24 | kaggle25 | Empty patches | Never edited | Hit time cap | Hit 28 calls | Repro commands per task | Share of agent time on repro | Phase 1 s per task |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `k1` | k1 prompt, 6 min | 17 | 10 | 10 | 9 | 10 | 6 | 15 | 4.3 | 26% | 306 |
| `k11` | #7 without the Reproduce step, 8 min | 17 | 9 | 10 | 6 | 8 | 2 | 16 | 4.4 | 28% | 283 |

- **Same solve count as k1 (17/40), and 10/25 like k2.** k11 gained 4 tasks (`fastapi_14458`, `rich_3470`, `rich_3521`, `fastapi_14349`) and lost 4 (`fastapi_12942`, `fastapi_14482`, `fastapi_14485`, `httpx_3672`): noise. `rich_3521` had never been solved by any earlier run.
- **Removing the step didn't remove reproducing.** Gemma still ran 4.4 repro commands per task and spent 28% of agent time on them (k1: 4.3 and 26%; k2 on kaggle25: 33%). It reproduces on its own, so this tested "no instruction to reproduce", not "no reproducing". Cutting it would take an explicit instruction.
- **Fewer empty patches and timeouts** (6 and 2 against k1's 9 and 6), but k1 ran at 6 min with an older prompt, so the cap likely explains most of it.
- **At 8 min the call cap binds, not the clock:** 16 of 40 tasks used all 28 calls, 2 hit 8 min.
- **12 h:** 283 s of Phase 1 per task is about 9.6 h for 120 tasks with vLLM startup, at public-task pace.
- Kaggle's own sandbox resolved 11; our Docker grader 17.
- The run used about 6.6 quota hours (3.3 h wall); `kaggle kernels logs` stayed empty for the whole run while the notebook page showed it running.

Eighth round (2026-10-28, local, free; GPU quota was 1.12 h until 2026-10-31): `k12` = k11 plus "Do not write reproduction scripts or run `python -c` checks, before or after the edit: the test file in step 3 is your check" and "If no test covers it, submit without a check". Both arms on **E4B on the local 5060**, all 40 tasks of `eval/kaggle40.txt`, 8 min / 28 calls, run side by side. Files in `build/k12-submission/`.

| Run (E4B, local) | Resolved (40) | Empty patches | Never edited | Median first-edit call | Timeouts | Tasks that ran pytest | Repro commands | Agent s per task |
|---|---|---|---|---|---|---|---|---|
| `e4b-k11` | 6 | 6 | 5 | 5 | 1 | 36 | 0 | 206 |
| `e4b-k12` | 5 | 4 | 4 | 5 | 0 | **27** | 0 | 194 |

- **E4B can't test repro changes: it doesn't reproduce.** 0 repro commands in both arms, and 0 in `e4b-k2`, whose prompt asked for one (31B in k11: 4.4 per task). Whether 31B obeys the no-repro line needs a 31B run.
- **No harm on edits:** empty patches, never-edited tasks and first-edit call held. The one solve lost (`requests_7427`) is a task that flips.
- **But k12 tested less:** as many tasks looked for a test file (32 each), but 27 ran pytest against 36. The "submit without a check" line likely gave it an exit. `build/k12b-submission/` drops that line and keeps the no-repro one.

Ninth round (2026-10-31, 31B on Kaggle, all 40 tasks of `eval/kaggle40.txt`): `k15` = k14's files (#10) at temperature 1.0, top_k 64. #10 itself runs k14 at 0.2 on the hidden tasks, so this run shows k14's prompt on 31B for the first time, not a temperature comparison. Files in `build/k15-submission/`. Compared with k11 (temperature 1.0, #8's prompt).

| Run | Resolved (40) | Dev 24 | kaggle25 | Empty patches | Never edited | Median first-edit call | Hit 28 calls | Repro commands per task | Share of agent time on repro | Tasks with at most 1 check after the first edit | Edits after the first check, per task | Phase 1 s per task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k11` | 17 | 9 | 10 | 6 | 8 | 11 | 16 | 4.6 | 30% | 21 of 38 | 0.6 | 283 |
| `k15` | 17 | 11 | 10 | 7 | 8 | 10.5 | 14 | 3.8 | 24% | **28 of 38** | **0.1** | 272 |

- **Same solve count again (17/40):** k15 gained `fastapi_12942`, `httpx_3672` and `rich_3063` and lost `fastapi_14349`, `rich_3278` and `rich_3470`. Noise.
- **Gemma partly follows a count rule.** "One check, one repair" cut repeat checking (28 of 38 editing tasks checked at most once, against 21) and edits after the first check (0.1 per task against 0.6). The style instructions of earlier rounds (terse thinking, no reproducing) changed nothing.
- **Pacing didn't move:** first edit, empty patches and never-edited tasks are where k11 had them.
- **12 h:** 272 s of Phase 1 per task is about 9.1 h for 120 tasks plus vLLM startup (280 s), at public-task pace. The run used 6.35 quota hours.
- Kaggle's own sandbox resolved 10; our Docker grader 17.

Tenth round (2026-11-01, 31B on Kaggle, all 40 tasks of `eval/kaggle40.txt`): `k16` = k13's prompt (#9, our best draw) at temperature 1.0, top_k 64, with 32 calls instead of 28 and the call plan's "explore nothing new" line moved from call 20 to 24. Files in `build/k16-submission/`; submitted as #11.

| Run | Resolved (40) | Dev 24 | kaggle25 | Empty patches | Never edited | Edited by call 12 | Median first-edit call | Hit 28 calls | Hit 32 calls | Hit 8 min | Calls per task | Repro commands per task | Phase 1 s per task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k11` | 17 | 9 | 10 | 6 | 8 | 17 | 11 | 16 | - | 2 | 22.5 | 4.6 | 283 |
| `k15` | 17 | 11 | 10 | 7 | 8 | 18 | 10.5 | 14 | - | 3 | 21.7 | 3.8 | 272 |
| `k16` | 17 | 9 | 10 | 6 | 6 | 15 | 14 | 20 | 12 | 5 | 25.1 | 4.7 | 297 |

- **Same solve count a fourth time (17/40: k1, k11, k15, k16).** k16 gained `fastapi_14349` and `rich_3278` over k15 and lost `rich_3063` and `rich_3521`. No task was new to it. Public tasks still don't rank configs.
- **Extra calls mostly went to more looking:** of about 70 calls past call 28, 27 were `read_file`, 16 search or other commands, 13 repro, 14 `edit_file`.
- **Extra calls barely rescued anything:** 3 tasks made their first edit after call 28, and 1 solved (`fastapi_12942`, a task that flips). 2 fewer tasks never edited, against k15.
- **More calls moved the first edit later:** median call 14 against 10.5. This run also changed the prompt, so that can't be credited to the cap alone.
- **The cap still binds:** 12 of 40 tasks used all 32 calls, and 5 hit 8 min (k15: 3), the same drift k8 showed at 40 calls.
- **12 h:** 297 s of Phase 1 per task is about 9.9 h for 120 tasks plus vLLM startup (272 s). That is about 25 s per task over k15, or about 50 min over a full run. The run used about 6.9 quota hours (206 min wall).
- Kaggle's own sandbox resolved 9; our Docker grader 17.

Eleventh round (2026-11-05, 31B on Kaggle, all 40 tasks of `eval/kaggle40.txt`): `k17b` = k13's exact files (#9, temperature 0.2, 28 calls) plus one call-plan line: "Reproduce at most once: one script under `/tmp` or one `python -c`, written once. To check your edit, rerun that script or run the test file; don't write another." Files in `build/k17-submission/`. Not submitted. Earlier rows are at temperature 1.0, and k13's own files have never had a 31B notebook run, so there is no clean baseline. Repro counts here come from one ad hoc script run over all four traces; they land slightly under the earlier tables (k16: 4.5 against 4.7).

| Run | Resolved (40) | Dev 24 | kaggle25 | Empty patches | Never edited | Edited by call 12 | Median first-edit call | Repro commands per task | Scripts written per task | Tasks writing 2+ scripts | `edit_file` ok / failed | Edits missing `old_string` | Agent s per task | Phase 1 s per task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k11` | 17 | 9 | 10 | 6 | 8 | 17 | 11 | 4.5 | 3.7 | 23 | 75 / 68 | 58 | 286 | 283 |
| `k15` | 17 | 11 | 10 | 7 | 8 | 18 | 10.5 | 3.7 | 3.2 | 21 | 86 / 50 | 40 | 275 | 272 |
| `k16` | 17 | 9 | 10 | 6 | 6 | 15 | 14 | 4.5 | 3.9 | 27 | 78 / 48 | 38 | 300 | 297 |
| `k17b` | 17 | 10 | 10 | 5 | 4 | 13 | 15 | 3.4 | 2.7 | 25 | 85 / 27 | 10 | 281 | 278 |

- **Same solve count a fifth time (17/40).** Against k16 it gained `rich_3470` and `rich_3521` and lost `fastapi_14349` and `requests_7427`. No task was new.
- **The rule was only partly followed:** repro commands fell about a quarter from k16, but 25 of 40 tasks still wrote 2 or more scripts (at most 11).
- **Edits arrived broken far less often:** 10 calls missing `old_string` against 38-58. The cause is unclear: the new line doesn't touch editing, and temperature doesn't explain it either, since `k3` at 0.2 had 32 such calls on 25 tasks and `k2` at 1.0 had none.
- **Fewest never-edited tasks of the 40-task runs (4), yet the first edit came latest (call 15).** One run; read neither as an effect.
- **12 h:** 278 s of Phase 1 per task is about 9.3 h for 120 tasks plus vLLM startup (281 s). The run used about 6.4 quota hours (194 min wall).
- Kaggle's own sandbox resolved 11; our Docker grader 17.

Twelfth round (2026-11-05, 31B on Kaggle, all 40 tasks of `eval/kaggle40.txt`): `k18` = k13's exact files (#9) plus a "# Your memory" section (older tool results get erased around call 14; write `file:line` and the planned fix in your reply; read about 60 lines), "read those exact lines again" before each `edit_file`, and a heredoc fallback after two failed edits. Files in `build/k18-submission/`. Not submitted. No-match and missing counts leave out edits rejected because the call budget had run out.

| Run | Resolved (40) | Dev 24 | kaggle25 | Empty patches | Never edited | Edited by call 12 | Median first-edit call | `old_string` no-match, before / after first compaction | Edits missing `old_string` | First edit attempt after the budget ran out | Median first compaction call | Median read (lines) | Phase 1 s per task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `k17b` | 17 | 10 | 10 | 5 | 4 | 13 | 15 | 4/36, 6/59 | 10 | 3 | 15 | 31 | 278 |
| `k18` | 16 | 8 | 9 | 9 | 8 | 17 | 11 | 2/37, 4/48 | 16 | 4 | 15 | 31 | 267 |

- **No gain: 16/40, inside the noise.** It gained `fastapi_14349` and `requests_7427` and lost `fastapi_5624`, `rich_3470` and `rich_3521`. No task was new against k11, k15, k16 or k17b.
- **Gemma ignored the memory section:** reads stayed at a median of 31 lines, the first compaction stayed at call 15, and steps citing `file:line` stayed at 12. No step mentions memory or erasing.
- **It ignored the re-read rule too:** 34% of edits with an `old_string` directly followed a `read_file` (k17b: 41%), and those missed no less often (3 of 29, against 3 of 56 for the rest).
- **The fallback fired once in the 5 tasks with 2+ real edit failures:** `fastapi_14463`, after 7 edits missing `old_string`. It landed and the task solved, as it did in earlier runs without the fallback.
- **Stray files came back:** 5 of 31 patches (k17b: 0 of 35). k18 lacks k17b's "one script under `/tmp`" line, which may be the reason.
- **12 h:** 267 s of Phase 1 per task is about 8.9 h for 120 tasks plus vLLM startup (300 s). The run used about 6.3 quota hours (188 min wall).
- Kaggle's own sandbox resolved 8; our Docker grader 16.

Thirteenth round (2026-11-07, 31B on Kaggle, all 40 tasks of `eval/kaggle40.txt`, run side by side): two structural changes on k13's exact files (#9), compared with k17b (k13 plus one line). Files in `build/k20-submission/` and `build/k21-submission/`. Neither was submitted.
- `k20`: `max_tool_calls: 24` (call plan "24 tool calls", nothing new after call 18), so the harness's `budget_warning` fires at call 14 instead of 18.
- `k21`: a `SequentialAgent` with a read-only `locator` (`run_command` + `read_file`, `thinking_budget` 1,024, told "at most 6 tool calls", replying with a FILE / CODE / CAUSE / FIX / TEST report), then k13's agent as `fixer`. Both share the 28 calls, the 8 minutes and one history. A 3-task E4B smoke test (`e4b/results/e4b-k21-smoke`) solved 3/3 with output per call at k13's level.

| Run | Resolved (40) | Empty patches | Median first `edit_file` attempt (call) | Timeouts | Output tokens per task | Output tokens per call | Phase 1 s per task |
|---|---|---|---|---|---|---|---|
| `k17b` | 17 | 5 | 16 | 3 | 8,054 | 314 | 278 |
| `k20` | 17 | 10 | 15.5 | 3 | 7,762 | 322 | 260 |
| `k21` | 17 | 9 | 22 | 4 | 9,632 | 332 | 320 |

- **Same solve count a sixth and seventh time (17/40).** k20 gained `fastapi_14349`, `requests_7427` and `rich_3063` and lost `fastapi_5624`, `rich_3470` and `rich_3521`; k21 gained `fastapi_14349` and `requests_7427` and lost `httpx_3672` and `rich_3278`. No task was new.
- **The earlier warning didn't bring edits forward (k20):** the median first edit attempt stayed at call 15-16, and with 4 fewer calls empty patches doubled (10 against 5). It saved about 18 s per task.
- **The locator ignored its call limit (k21):** it used 3-29 calls per task (mean 18), 20 or more in 19 of 40 tasks, which solved 4. The 5 tasks where it stopped within 8 calls all solved. Every task got a report, but the fixer often had few calls left, so the first edit came at call 22.
- **k21 is too slow to submit:** 320 s of Phase 1 per task is about 10.7 h for 120 tasks plus vLLM startup, at public-task pace.
- Kaggle's own sandbox resolved 9 (k20) and 10 (k21); our Docker grader 17 each.

Fourteenth round (2026-11-08): two follow-ups from `docs/research-2026-11-07-gemma-accuracy-levers.md`.
- **Do failed runs reach a passing tree and then break it ("coherence collapse")? Almost never.** `scripts/replay_edits.py` re-applies each failed task run's successful `edit_file` calls to the snapshot with swegemma's own `apply_replacement` and grades the tree after each edit in Docker (k11, k15, k16, k17b, k18, k20, k21; at most 6 evenly spaced trees per task run).
  - 162 failed task runs: 52 never edited, 106 replay exactly (final diff matches the real patch), 4 don't (edits made through commands).
  - 168 intermediate trees graded; 4 passed, in 4 task runs (`rich_3470` k15, `requests_7427` k17b, `fastapi_14349` k17b, `fastapi_14482` k18). In two of them the breaking edit came straight after the passing one, with no check in between, so a "stop after one check" rule wouldn't have saved them.
  - So rewriting correct fixes costs at most about 1 task in 40 here. Not a lever.
- **k22: a fresh-context fixer.** k21's structure, but the fixer has `include_contents: none`, so it sees only the locator's final reply and its own steps (ADK starts its history at the latest event from the user or another agent). The locator's report now restates the issue in full (ISSUE line), since the fixer never sees the task message. Files in `build/k22-submission/`.
  - With `include_contents: none`, compaction is never applied to the fixer's view, so its context is bounded only by its own calls.
  - A harness nudge (agent stops without `submit_patch`) is a new user message, so it re-runs the whole `SequentialAgent`: the locator writes a second report and a fresh fixer starts over (edits already made stay on disk).
  - E4B smoke test (`e4b/results/e4b-k22-smoke`, `build/smoke3.txt`): 3/3 solved; the fixer's first prompt was about 2k tokens (locator at that point: 5-6k); peak prompt 8.5k (k13: 14.8k). Output per model call 407 tokens against k13's 275 (k21: 404), and total output 56% above k13, from 1,000-1,700-token reports and one nudge re-run. Time per task wasn't comparable (grading shared the CPU).

Fifteenth round (2026-11-08, free, traces only): why tasks fail, from all 562 task runs on `eval/kaggle40.txt` (18 runs, k6 and k17 left out). Reports in `results/anatomy/never/REPORT.md` (ours) and `results/anatomy/flip/REPORT.md` (written by a DeepSeek V4.1 helper; its numbers were spot-checked).
- **The 40 tasks split 8 always solved, 14 flip, 18 never solved** (240 runs, 0 solves).
- **About 11 of the 18 can't be won by any config:**
  - 7 have tests that require something the issue never states. Examples: fastapi_14479's issue quotes `Query param 'data' must be of one of the supported types`, which all 8 runs copied, while the test wants `Query parameter 'q' must be one of the supported types`; "fix fonts"; "Fix #3104"; exact new colours.
  - 4 are 100-650-line features.
  - **Judge configs on the other 29 tasks.** If the hidden set is built the same way (PR text as the issue), a similar share of it is dead weight too.
- **The winnable failures are pacing first, precision second.** The flip tasks' 102 failures break down as:
  - 57 with no source edit. 20 of those attempted their first edit after the call budget was spent.
  - 16 right file, wrong function.
  - 11 partial fixes (one case missing, e.g. fastapi_14482's `TypeAdapter` config applied to `BaseModel` fields too).
  - 9 where an extra edit broke a right fix.
  - 7 blocked only by malformed `edit_file` calls.
  - 8 where the visible test contradicts the new one.
- **The file is found early; the calls go after that.** From the first read of a gold file to the first edit, failed runs of flip tasks spend 14.5 calls against 8.5 for solved runs of the same tasks (always-solved tasks: 4.5).
  - The extra 6 calls are spread out: +1.6 re-reads of the gold file, +1.4 repro, +1.9 searches, +1.0 other files.
  - Never-solved runs look like the failed flip runs (14.8).
- **Reads are small:** a median of 26-39 lines per `read_file` (cap 150). Failed runs made 12.1 reads before their first edit; solved runs of the same tasks made 8.3.
- **Empty patches are a call problem, not a time problem:** in the never-solved tasks they ended at 28 calls with a median of about 280 s of 480 used.
- **Example of a fix that was never checked:** in fastapi_11355 (13 of 18 runs edited the gold file), runs used `typing.get_type_hints`, which drops `Annotated[..., Depends()]`, so the endpoint returned 422. Running the issue's own scenario once would have shown it.

Sixteenth round (2026-11-09, 31B on Kaggle, all 40 tasks of `eval/kaggle40.txt`): `k23` = k13's exact files (#9) plus one call-plan line aimed at the fifteenth round's 14.5-against-8.5 gap: "Once you have read the function you will change, make your first edit within your next 3 tool calls. Tests and scripts come after that edit, not before it." Files in `build/k23-submission/`. Not submitted. Pacing columns come from `scripts/pacing_stats.py` (gap = calls from the first read of a gold file to the first `edit_file` attempt).

| Run | Resolved (40) | Winnable (29) | Gap (calls) | Edit within 3 calls of the first gold read | Reads before the first edit | Median first edit attempt (call) | First edit after the budget ran out | Empty patches | Output tokens per call | Phase 1 s per task |
|---|---|---|---|---|---|---|---|---|---|---|
| `k17b` | 17 | 17 | 9.6 | 9 of 38 | 9.9 | 16 | 3 | 5 | 324 | 278 |
| `k20` | 17 | 17 | 9.0 | 12 of 37 | 8.8 | 15.5 | 0 | 10 | 302 | 260 |
| `k23` | 16 | 16 | 9.1 | 7 of 35 | 9.0 | 15 | 5 | 7 | 311 | 290 |

- **Gemma ignored the rule.** The gap stayed in the 9-12 range of every earlier run, and fewer tasks edited within 3 calls of reading the gold file than in k17b or k20. The count rule that worked in k15 ("one check, one repair") counts events Gemma produces itself; this one hangs on "the function you will change", which the model decides only late.
- **16/40, inside the noise:** gained `rich_3063` and `fastapi_14349`, lost `fastapi_12942`, `rich_3470` and `rich_3521` against k17b. No task was new against k11-k21.
- **Too slow to submit by the 285 s rule:** 290 s of Phase 1 per task, about 9.7 h for 120 public tasks plus vLLM startup (295 s). Output per call stayed at k13's level, so the time came from more calls per task (24.3 against 22.8) and 4 tasks at 8 min.
- **Lesson: nothing has yet moved the first edit earlier.** The call plan's "edit by call 12" was ignored from k1 on, and k20's earlier `budget_warning` and now k23's line left the median first edit at call 15-16. Pacing needs a structural lever, not another sentence.

Seventeenth round (2026-11-09, free, traces only): where the calls go after the agent has seen the lines the gold patch changes (a `read_file` or `sed -n` whose range covers a gold hunk), on the eight 8-minute, 28-call runs (k11, k15, k16, k17b, k18, k20, k21, k23). Scripts in `results/anatomy/stall/`.
- **On these runs the 40 tasks split 11 always solved, 9 flip, 20 never;** 9 of the 20 are winnable (not in the eleven of the fifteenth round): fastapi_11355, 14246, 14371, 14448, 14455, 14482, 14485, rich_3468, rich_4076. The 9 flips average 5.8 solves per run, so a perfect pacing fix on them is worth at most about 3 of 40; the extra 0.24-0.29 has to come from the winnable never-solved tasks.

| Tasks (8 min runs) | Runs | Median call that first shows the gold lines | Median first `edit_file` attempt | Runs with first edit at call 22 or later |
|---|---|---|---|---|
| Always solved | 88 | 2 | 7.5 | 5 |
| Flip | 72 | 3 | 16 | 22 |
| Winnable, never solved | 72 | 7 | 24 | 46 |
| Unwinnable | 88 | 3 | 20 | 33 |

- **The winnable never-solved tasks run out of calls before the fix is complete:** the first edit lands at about call 24 of 28, so there is no room for a check or a second attempt. Their final patches touch the right file in most runs but cover a minority of the gold hunks (fastapi_14448 3 hunks in 2 files, 14482 5, rich_3468 4, 14371 12 in 4 files): multi-place fixes that the budget ends halfway through.
- **What fills the gap after the gold lines are on screen** (all runs; flip solved against flip failed, calls per run): re-reads of the gold file 2.3 against 3.6, repro 2.5 against 4.0, searches 1.3 against 2.9, other files 0.6 against 1.7.
- **Bigger reads would save about 4 calls per run where it matters:** covering the same lines the runs read before their first edit with 150-line windows takes 6.3 reads instead of 10.2 on the winnable never-solved tasks, 4.3 instead of 9.0 on failed flip runs, 3.4 instead of 5.9 on solved ones (a lower bound on calls needed, chosen after the fact).
- **Never-edited flip failures are a 6-minute-era problem:** 24 of 31 hit the 6 minute cap (k1-k10); at 8 minutes only 4 of 42 failed flip runs never edited.
- **Repro quoting eats whole runs on backslash tasks:** k17b rich_3063 spent calls 5-24 on `python -c` and heredoc quoting of a trailing backslash plus four malformed `read_file` calls, and edited at call 25.
- **The harness has no other lever for reads:** `read_file` caps at 150 lines whatever the arguments; the graph tools return names, not code (`search_similar_code` returns snippets).

Eighteenth round (2026-11-10, 31B on Kaggle, all 40 tasks of `eval/kaggle40.txt`): `k26` = k25 with the "5 or fewer calls remain" line reworded (stop reading and searching, make the edits the fix still needs, one check only if none was run, then `submit_patch`). Files in `build/k26-submission/`. Not submitted. It is also the first 31B run of k25's "edit within 2 calls of the first `budget_warning`" line, which k26 keeps unchanged. Baseline: k11, k15, k17b, k18, k23 pooled (200 task runs), per run.

| Run | Resolved (40) | Empty patches | Unedited when the warning first appears (call 18) | of those, edit attempt by call 20 | by call 23 | Last five calls of capped runs: reads + searches / successful edits | Hit 28 calls | Output tokens per call | Phase 1 s per task |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 16-17 | 6.8 | 18.2 | 15% (14 of 91) | 38% | 62% / 20% | 16.2 | 311 | 278 |
| `k26` | 17 | 6 | 17 | 6% (1 of 17) | 29% | 51% / 20% | 11 | 317 | 259 |

- **Same solve count an eighth time (17/40).** Against k17b it gained `fastapi_14485` and `requests_7427` and lost `rich_3521` and `rich_3278`. `fastapi_14485` had never been solved in the eight earlier 8-minute runs; its first edit landed at call 26.
- **Gemma did not follow either warning rule.** Only 1 of the 17 runs unedited at the warning attempted an edit within 2 calls, and the share of successful edits in the last five calls stayed at 20%. So #15's 0.20 can't be credited to k25's lines; read it as a draw of k13's agent.
- **The model's thoughts mention the remaining calls only when the warning reads 0-2:** 5 of 40 tasks mention it at all (k17b 7, k23 12), each at 2 or fewer left. One run quoted the new line back after its edit had already been rejected (`rich_3942`).
- **Timing is fine:** 259 s of Phase 1 per task (vLLM startup 298 s), under the 285 s rule. Fewer runs hit the cap (11 against 16), which one run can't separate from noise.
- Kaggle's own sandbox resolved 9; our Docker grader 17. The run used about 6.1 quota hours.

Nineteenth round (2026-11-11, 31B on Kaggle, 13 hard tasks): `k28` = k27 plus the "arm A" prompt bundle from `docs/research-2026-11-11-solve-more.html`. Files in `build/k28-submission/`. Not submitted.
- **The bundle:** the issue pinned at the end of `system.md` with `{problem_description}`; a "Trying the issue's scenario" section with a `python3 - <<'PY'` example ("call the library the way the issue does", "don't use `python -c`"); "right after your first edit" a `git grep -n "changed_name" -- '*.py' | head -30` for the other places; a quoted-heredoc replace command to use after two failed `edit_file` calls; "if `patch_size` is 0, make the edit and call `submit_patch` again, then call no more tools".
- **The run:** only 3.35 quota hours were left, so it ran the flip and winnable tasks of `build/armA-31b-tasks.txt` in order under `--budget-hours 1.35` and finished 13 (`build/armA-31b-done13.txt`). These are the hard tasks: earlier runs take 318-370 s of Phase 1 on them against 259-290 s on all 40. It is also the first 31B run of k27's templates. Columns come from `archive/research_notes/2026-11-11-solve-more/armA/stats.py`; "scripts" are heredoc, `python -c` and `python /tmp/x.py` commands.

| Run (same 13 tasks) | Resolved | Empty patches | Hit 8 min | Phase 1 s per task | Output tokens per model call | Output tokens per task | Scripts per task | Share of output spent on script calls | `python -c` calls | Heredocs (quoted) | Script SyntaxErrors |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `k17b` | 6 | 1 | 3 | 348 | 389 | 10,265 | 4.8 | 31% | 18 | 36 (0) | 11 |
| `k23` | 5 | 2 | 2 | 334 | 372 | 9,920 | 3.4 | 25% | 6 | 33 (7) | 4 |
| `k26` | 6 | 4 | 4 | 331 | 408 | 9,510 | 3.4 | 29% | 21 | 19 (0) | 6 |
| `k28` | 6 | 4 | 4 | 356 | 434 | 10,487 | 6.1 | 43% | 4 | 71 (71) | 1 |

- **No gain: 6 of 13,** where k11, k15, k17b, k18, k23 and k26 solved 5-6 of the same tasks. It solved `fastapi_14485` (1 of 6 earlier) in 19 calls and lost `requests_7427`, `fastapi_12942` and `rich_3521` (3-4 of 6 earlier each) with empty patches.
- **The script example was copied exactly, and it made Gemma script more.** All 71 heredocs were quoted `python3 - <<'PY'` (22 of 196 in the six earlier runs), `python -c` nearly vanished and SyntaxErrors fell to 1. But scripts per task rose to 6.1 from 3.2-4.8 in k17b-k26, and 4.8 of them came before the first edit (1.9-2.4). Three tasks hit 8 min with no successful edit after single script calls of 2,000-5,000 output tokens (`rich_3521`: two scripts took 9,400 tokens).
- **Timing is at the top of the range, not clearly past it:** 356 s against 318-370 s for the earlier runs on these tasks. Scaled to all 40 tasks that is about 287 s, right at the 285 s rule. Output per model call (434) is above every earlier run on these tasks (372-408).
- **The fallback edit command was used, then rewritten into a no-op.** In `fastapi_12942`, after 6 broken `edit_file` calls the model ran the command with the exact gold fix in it, but replaced the last two lines with its own regex branch whose normal path writes the file back unchanged and prints "replaced". It then spent its last 7 calls on scripts, and `submit_patch` returned `patch_size` 0 with the budget gone. A fallback has to show its own result (`git diff --stat`), and a template with an `if` in it invites a rewrite.
- **Ignored:** the grep after the first edit (4 of 10 editing tasks grepped later, none as the next call; 35% in earlier runs). k27's templates too: `grep -A` in 2 of 13 tasks, 0 of 2 test runs piped to `tail`, median `read_file` span 21 lines (26-31 before). Only 2 test runs in 13 tasks.
- **The issue pin works:** on `requests_7205` the first prompt grew by 557 tokens, exactly the tokenizer's count for the new prompt with the issue filled in (prompt additions 416 tokens; issues are a median 95 tokens on `eval/kaggle40.txt`, largest 3,113). Its effect on solves can't be seen at this size.
- **E4B smoke beforehand** (two paired runs of k27 and k28, 10 tasks each, `e4b/results/e4b-k27-armA*`, `e4b/results/e4b-k28-armA*`): solved 3 and 3 against 2 and 2, output per model call 456 in both arms, calls per task 10.7 against 8.8. E4B wrote no scripts in either arm. It copied the fallback command in one task (twice, unchanged), with an `old` text carrying doubled backslashes, so it matched nothing.
- **`submit_patch` facts** (`swegemma/tools/execution.py:77-114`, `harness/agent_runner.py:1048-1061`): it can be called again and the last call wins. A submit with an empty diff still counts as submitted, so the harness's fallback (diff of the tree when the agent stops) is skipped: an edit made after an empty submit is lost unless `submit_patch` is called again.
- **`build/k28b-submission/`** (`armA/make_k28b.py`, validated, run on no model): k28 with the fallback cut to an assert plus `git diff --stat` and "run it as written", the script section turned into "at most one script before your first edit, under 15 lines; after the edit rerun that same script once", and the post-edit grep sentence dropped.
- Kaggle's own sandbox resolved 3; our Docker grader 6. The run used 2.8 quota hours (84 min wall; vLLM startup 278 s).

Twentieth round (2026-11-12, local, free): does a locator-then-fixer tree fix E4B's wrong-file edits? Three arms on **E4B on the local 5060**, two runs each, all 40 tasks of `eval/kaggle40.txt`, 8 min / 28 calls, two runs side by side per batch (`e4b/build/e4b-locator-pairs.sh`, results in `e4b/results/e4b-loc-*`). Baseline = the files of #17 (`e4b/build/k25-e4b-submission/`); k21 = locator and fixer sharing one history; k22 = fixer with `include_contents: none`. Failure columns come from `archive/research_notes/2026-11-12-next-levers/e4b_anatomy.py`.

| Arm (E4B, local) | Resolved (40), run 1 / run 2 | Solved in either run | Failed runs that edited only non-gold files | Failed runs that edited a gold file | Agent s per task | Output tokens per task |
|---|---|---|---|---|---|---|
| baseline (k25) | 5 / 6 | 6 | 13 / 16 | 19 / 16 | 183 / 203 | 6,503 / 5,426 |
| `k21` | 7 / 6 | 8 | 12 / 15 | 18 / 16 | 247 / 239 | 7,166 / 7,773 |
| `k22` | 11 / 7 | 12 | 11 / 13 | 17 / 17 | 188 / 202 | 7,168 / 6,624 |

- **No arm passed the rule set beforehand (+3 over baseline on both runs).** k22 drew 11 then 7; k21 is level with the baseline.
- **The locator did not fix localization:** wrong-file failures stayed at 11-15 per run against 13-16. E4B's locator points at the wrong file about as often as the single agent picks it.
- **k22 leans positive but isn't shown:** mean 9.0 against 5.5, and it solved 6 tasks neither baseline run did (`fastapi_14349`, `14361`, `14455`, `14492`, `rich_2725`, `rich_3470`) while losing none. Two runs with a 4-task spread can't separate +1 from +3; it needs 2-3 more pairs before it earns a submission.
- **k22 costs no time on E4B** (188-202 s per task, as the baseline); k21 costs about 50 s more.
- **Edits still miss about half the time in every arm** (41-71 failures against 53-78 successes per run), mostly wrong text or several matches, not copied escapes.

- **Gemma never makes parallel tool calls:** 0 of 2,115 model steps in k1/k2/k7 had more than one call, though 63% of calls were a lookup (`read_file`, grep/find/ls, cat/sed) straight after another lookup.
- **Repro scripts often fail to parse:** 21 SyntaxErrors in 50 tasks (k2, k7), all in the agent's own scripts. Eight were `python -c` one-liners with `def` or `class` after a `;` (the prompt's example is `python -c "..."`); the rest were heredoc scripts.
- **A rare failure: malformed tool calls.** The model sometimes writes `<|tool_call>call:grep ...` as text (a tool that doesn't exist), the parser drops it, and after 3 nudges the harness ends the task. Seen in 1-2 tasks per run; it cost one task in k5. A prompt line like "run grep and other shell commands through `run_command`" may prevent it.
- **Kaggle runs at most 2 GPU notebooks at a time** ("Maximum batch GPU session count of 2 reached"); a third push fails and must wait.
  - **A kernel whose first push hit that limit stayed broken:** every later version of `pit-crew-eval-k6` started with no datasets attached and the competition at `/kaggle/input/gemma-4-developer-agent` (not `/kaggle/input/competitions/...`), so the kernel's wheelhouse check stopped it in under a minute. The same files under a new name (`k6b`) ran normally. Use a new `--name` rather than re-pushing.
  - **A first push that fails on login does the same:** on 2026-11-05 `k17`'s first push hit an oauth2 500 (expired token), and its retry stopped in seconds with the same symptoms. `k17b`, the same files under a new name, ran. Refresh the token before pushing after a long gap.
- **Submissions can't use callbacks** (`before_tool_callbacks` etc. in the schema): swegemma calls `compile_submission` without a `CallbackRegistry`, so any named callback raises `CallbackNotFoundError`. A per-call budget display (Google's budget tracker) is only possible through the prompt, e.g. telling the agent to call the free `get_status`.

## Fine-tuning (started 2026-11-13)

- **Moved 2026-11-17:** all E4B work (fine-tuning and E4B runs) lives under `e4b/`, so it doesn't mix with the 31B work. Paths below are already updated. The served `data/models/gemma-4-e4b-it-qat-w4a16-ct` and the MLflow store `data/mlflow` stay at the root (shared).

- **Goal:** train Gemma so its first fix attempt is correct. 31B is the target; E4B is the test route, trained locally first, and may also serve the E4B track.
- **Data:** a mix of synthetic gold paths from public SWE datasets (issue, search, read, correct `edit_file`, rendered in the harness format) and our own solved 31B Kaggle runs. Hold fastapi, rich, requests and httpx out of training data, since they are our eval tasks.
  - Sources in `e4b/data/train-src/` (gitignored): `nebius/SWE-rebench` filtered split (CC-BY-4.0: 6,542 tasks, 1,790 repos, Docker images with tests), `princeton-nlp/SWE-bench_oracle` train split (edited files' full contents).
  - Unquantized E4B: `google/gemma-4-E4B-it` on Hugging Face (not gated, Apache 2.0), in `e4b/data/models/gemma-4-e4b-it`. Kaggle's copy downloaded at about 150 kB/s.
- **Rendering is solved exactly:**
  - `scripts/log_proxy.py` sits between the harness and vLLM (proxy on 8000, vLLM on 8001) and saves every request and response.
  - `e4b/train/gate_render.py` re-renders the captured requests through vLLM's `/tokenize` and matched `prompt_tokens` 10 of 10.
  - `e4b/train/check_target.py`: rendering the conversation plus the model's reply gives the prompt as an exact prefix; the suffix (thought, tool call, stop token) is as long as the real completion.
  - So training samples are built as OpenAI-style messages (`reasoning_content` and `reasoning` on assistant turns, tool results as the tool's JSON string) and tokenized by the same template.
- **Tool results reach the model JSON-escaped once,** as the 2026-11-11 helper said: the `tool` message content is the tool's JSON string, with no extra `{"result": ...}` wrapper.
- **Render with vLLM's `/tokenize` on the served QAT model, not with HF's `apply_chat_template`.**
  - The HF checkpoint's `chat_template.jinja` is a newer "canonical" template (2026-07-09) that differs from the QAT model's, which is what the scorer runs.
  - Even with the QAT template, HF rendering drifts 1-26 tokens from vLLM on captured requests (`e4b/train/sanity_loss.py`); `/tokenize` matched 10 of 10. The tokenizer vocab is identical.
- **E4B QLoRA fits on the 8 GB 5060** (`e4b/train/feasibility.py`, `e4b/train/e4b_load.py`, env `.venv-train`: torch 2.10 cu128, transformers 5.13.1, peft, bitsandbytes):
  - Decoder linears in nf4 on the GPU (1.84 GiB), embeddings in bf16 (1.25 GiB), the per-layer-embedding table (5.25 GiB) in CPU RAM with a CPU lookup. Loading takes 15 s and uses 3.2 GiB of VRAM.
  - Required: `model.train()` (otherwise gradient checkpointing is off), the loss computed in checkpointed 64-token chunks over the target only (full logits over a 262k vocab don't fit), and 8-bit AdamW.
  - LoRA r16 on all 7 projections (35M params). Up to 6,144 tokens at 18.5 s per step; with `--offload` (saved activations in CPU RAM) up to 8,192 at 30 s per step. 10k runs out of memory. About 270-330 tokens/s.
  - Sanity check: loss on E4B's own captured replies is 0.37-0.60.
- **Synthetic episodes from SWE-rebench (2026-11-15):** each episode is the harness's real first messages, then `read_file` of the code around the fix and the gold fix as `edit_file` calls, with a teacher-written thought before each call. Pipeline, in order:
  1. `e4b/train/fetch_src.py`: selects tasks (no eval repos; only `.py` source changes, doc/changelog edits dropped; 1-3 files; at most 8 hunks; no new or renamed files: 5,403 of 6,542) and does a blobless shallow fetch of each repo at `base_commit` (about 1.5 s per task). Writes `e4b/data/train-src/snap/<id>/` (`tree.txt`, `base/`, `gold/`, `meta.json`). About 0.5% of repos are gone from GitHub.
     - **Use `patch`, not `git apply`, there:** the snapshot dir is inside this repo's worktree, where `git apply` silently skips every path (it resolves them from the repo root).
  2. `e4b/train/build_edits.py`: base vs gold through difflib, changes within 3 lines merged, context added until `old_string` is unique; edits that change only comments or docstrings (same AST) are dropped; replayed with swegemma's own `apply_replacement` (must be an `exact` match and give gold's code). Each edit is preceded by a `read_file` of up to 150 lines from the enclosing `def`. At most 6 edits. About 92% of fetched tasks survive. Repo-disjoint `holdout` split: md5(repo) % 25 == 0 (about 3%). Output `e4b/data/train-src/episodes.jsonl`.
  3. `e4b/train/harness_format.py`: the task message comes from swegemma's own `build_agent_prompt` with an emulation of the harness's `find` tree, which must also list `pytest.ini` and `conftest.py` (the harness writes both before taking the tree). Both captured task messages match exactly. System prompt and tool schemas come from the k25 capture.
  4. `e4b/train/teacher.py` + `e4b/train/teacher_prompt.md`: the teacher (31B) gets the issue, the tree and the steps (added comments stripped from `new_string`, so gold comments can't leak) and writes a verdict (SUPPORTED / PARTIAL / UNSUPPORTED) plus one note per step. `teacher.py check` rejects notes with code names the agent couldn't have seen yet (the issue, the tree, code read so far, the call's own arguments), banned phrases ("correct fix", tests, steps) or lengths out of range. An E4B dry run showed both leak kinds: a reason copied from a gold comment ("non-empty string, as per the specification") and read notes naming classes only found inside the file about to be read.
  5. `e4b/scripts/kaggle_teacher_push.py` / `e4b/scripts/kaggle_teacher_kernel.py`: the teacher run on 4x L4 (wheelhouse, pre-read, `VllmServer`, concurrent requests, `teacher_out.jsonl`). Trial on 200 prompts (2026-11-15):
     - `t1` got 2x T4: a kernel gets 4x L4 only with `competition_sources: ["gemma-4-developer-agent"]` attached (our inference). The kernel now exits unless it sees 4x L4.
     - `t2` got 4x L4 but vLLM ran out of memory warming up the sampler (256 dummy requests), because the env block lacked `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`. The engine died while the API process lived, so `VllmServer` waited out its full timeout: 2.14 quota hours for nothing. Copy the eval kernel's env block whole. The kernel now passes `--max-num-seqs 64`, uses a 1,200 s startup timeout, and runs a watchdog that kills the server when its log shows an engine failure.
     - `t3` ran: vLLM up in 283 s, 200 prompts in 19.4 min at 48 concurrent (224 output tok/s, still rising at the end), 26 min wall, about 0.9 quota hours. Median output 1,294 tokens, about three quarters of it thinking. `teacher.py check`: 115 of 200 usable (SUPPORTED 96 of 142, PARTIAL 19 of 49, UNSUPPORTED 7, unparsed 2). Rejections: 68 leaks (58 in read notes, some false positives on prose names like `NumPy`), 47 first-edit notes under 25 words. Hand-graded 20 usable ones: the 14 SUPPORTED were good; about half the 6 PARTIAL had notes that don't match their edit or invent a rationale, so train on SUPPORTED only. About half the outputs copy the new code into the note as a code block.
     - After `t3` (2026-11-16): the prompt now forbids code blocks and new code in notes, asks read notes not to name code in a file not yet seen, and allows 20-80 words for a first edit of a line or two. `teacher.py check` strips fenced code from notes, rejects PARTIAL unless `--allow-partial`, allows first edits of 1-2 lines from 15 words, skips typing names, dunders and prose CamelCase found case-insensitively (`NumPy`), and writes usable notes with `--out`. Re-checked `t3`: 104 of 142 SUPPORTED usable (was 96), in `e4b/data/train-src/teacher/t3.notes.jsonl`; the 37 leaks left are mostly read notes naming functions before the read. `t4` (2026-11-16, same first 100 tasks as `t3`, new prompt): 17.7 min wall, 100 prompts in 10.7 min, no errors. Code blocks in notes 0 (t3: 48 of the same 100). Usable 59 of 75 SUPPORTED (t3 on the same tasks: 54 of 75); leak rejections 19 (31), short first edits 12 (20). Hand-read 8 usable: all fine. The leaks left repeat on the same tasks in both runs (`_fix_py2_compatible` etc.), so they come from the episodes, not the prompt. One episode-order quirk: edits are ordered by file position, so a cleanup edit (removing an import) can come before the main fix and get a weak note (`gammapy__gammapy-5149`).
  6. `e4b/train/render.py`: episode + notes into the litellm message shape, tokenized through vLLM `/tokenize`; one sequence per episode, loss on every assistant turn (thought, call, stop token). It checks that each turn renders as a prefix of the full episode, so earlier thoughts stay in the history; all rendered E4B dry-run episodes passed.
- **Review and rebuild (2026-11-16).** Four Fable 5.2 reviewers (idea, data, code, then the rebuilt pipeline) found that steps 2-5 above produced episodes no agent could reproduce. Episodes v1 are kept in `e4b/data/train-src/episodes.v1.jsonl`; `t3`/`t4` notes belong to v1 and are stale. Fixes:
  - **Every episode opened with a `read_file` at the gold lines, with no search** (4,924 of 4,924; the file was absent from the tree in 25% and named in the issue in 20%). Training on that teaches line numbers the agent can't know. Now:
    - Every read follows a search on a real checkout: `e4b/train/fetch_repo.py` makes a sparse `.py`-only checkout per task in `e4b/data/train-src/repos/` (13 GB, about 19 min for 5,379).
    - `build_edits.py` emulates `git grep -n "name" -- '*.py' | head -20` for a new file and `grep -n "name" file` for a known one. The emulation matched real git byte for byte on 4,806 searches.
    - Reads start near a hit (at most 50 lines above it). A two-hop path covers issues whose name lands elsewhere in the file first.
  - **Search names** come only from code-like text in the issue: identifier-shaped names, whole `spans`, `name(`, `.name`, imports and traceback frames. Later searches use names from code already read, with comments and strings stripped. The tree, URLs, file names and prose words are not names. The first rebuild had 22% junk searches ("that", `github.com`, `LICENSE`).
  - **Ordering and filters:**
    - Import-only edits now come after the fix.
    - Lines already on screen aren't re-read, and an identical search isn't repeated.
    - Dropped: setup.py and version files, version-string edits, edits that use a helper defined once or twice in the repo but never shown, and duplicate issues or edit sets.
  - **Other fixes:**
    - The `fetch_src.py` temp-dir collision for ids containing a dot (46 of 68 snapshots were damaged; refetched).
    - `ensure_ascii=False` in tool results.
    - `small_edit` now counts changed lines only.
    - The leak check no longer lets an edit note name helpers found only in the gold `new_string`.
    - Each episode carries a `hash`, which the kernel passes through and `teacher.py check` and `render.py` verify.
    - The teacher prompt covers search notes, and its verdict now also judges the searches.
    - Kernel: the watchdog runs for the whole job, a worker error can't end the job, the budget defaults to 9.5 h, and `--skip-done` resumes from earlier outputs.
  - **Cost: fewer episodes, and more of them single-file.**
    - 2,683 kept (2,590 train, 93 holdout) against 4,924 in v1.
    - Main losses: no search leads to the edit 1,651, unseen helper 436, too many edits 282, setup or version 216.
    - Multi-file share is 16% (v1: 23%); 3 or more edits 30% (37%).
    - 26% of searches use a plain code word (`main`, `update`, `value`); the teacher's verdict now judges them.
  - **Prompts:**
    - Trial: `e4b/data/train-src/teacher/trial100v4.jsonl`.
    - Holdout: `holdout.jsonl` (93 prompts).
    - Full: `train_all.jsonl` (2,590 prompts, 38 MB).
  - **`t5` (2026-11-16, the 100 trial prompts on v2 episodes):**
    - Run: 18.7 min wall, 0 errors, all 100 ended with `stop`, median output 1,232 tokens.
    - Verdicts: SUPPORTED 71, PARTIAL 21, UNSUPPORTED 8.
    - Usable: 59 of the 71 SUPPORTED, in `e4b/data/train-src/teacher/t5.notes.jsonl`. `t4` on v1 episodes had 59 of 75.
    - Rejections among SUPPORTED: 14 leaks (some false positives, such as `DataFrame` and `lru_cache`) and 3 short notes.
    - Hand-read 6 usable episodes: the notes, search notes included, are fine. Weak searches remain (`load`, `chain`, `decode`), each still leading to the right file.
    - Several PARTIAL verdicts flag gold edits unrelated to the issue (extra refactors). The teacher is judging the episodes, not just writing notes.
  - **`t6` (2026-11-16, the full run: 2,590 train plus 93 holdout prompts, from the private dataset `woonerv/pit-crew-teacher-prompts-full`):**
    - Run: 318.6 min wall, about 10.6 quota hours. 0 errors, no stop before the end, 182 output tok/s.
    - 29 outputs hit the 4,096-token limit.
    - Verdicts: SUPPORTED 2,070, PARTIAL 419, UNSUPPORTED 136, unparsed 58. 0 hash mismatches.
    - Usable: 1,651 (80% of SUPPORTED), 1,592 train and 59 holdout.
      - All: `e4b/data/train-src/teacher/t6.notes.jsonl`.
      - Split: `t6.train.notes.jsonl` and `t6.holdout.notes.jsonl`.
    - Rejections among SUPPORTED: 416 leaks, 115 length, 12 banned phrases.
    - Hand-read 4 more usable episodes: fine.
  - **A catastrophic-backtracking regex in `_code_only` hung the first full rebuild** on `googleapis__python-bigquery-66`; fixed by making the string-literal alternatives non-overlapping.
  - **Training (2026-11-16/17):**
    - Base: `google/gemma-4-E4B-it-qat-q4_0-unquantized` in `e4b/data/models/gemma-4-e4b-it-qat-q4_0-unquantized` (16 GB from Hugging Face, not gated; about 65 min at 3.5 MB/s through Xet, which buffers before writing, so the folder size looks stuck).
    - Rendered: all 1,651 `t6` episodes in `e4b/data/train/t6.all.jsonl` (2.4 min, 0 prefix failures). Median 5,416 tokens, 172 over 8,192 (the old 1-in-4 estimate was for v1 episodes).
    - `e4b/train/sft.py`: the trainer. Episodes over `--max-len` 8,192 are cut at the end of an assistant turn and kept only if the first edit survives (1,479 whole, 134 cut, 38 dropped). Saved activations go to CPU only above 6,144 tokens. Loss is the mean over target tokens. About 275 tok/s, peak 6.5 GiB.
    - **Holdout loss before training: 0.875 on the QAT-unquantized base** (the plain `gemma-4-E4B-it` gave 1.31 on 4 of the same episodes in a smoke run), so the QAT base is the right one to train on.
    - **vLLM load test passed:** a smoke adapter (PEFT, regex `target_modules`) loads on `gemma-4-e4b-it-qat-w4a16-ct` with `--enable-lora`, changes logprobs, and covers all 258 language-model modules (42 layers x 7, minus k/v on the 18 KV-shared layers). vLLM ignores only vision-tower modules. `adk_submission` reads the rank from `adapter_config.json`.
    - **`e4b/train/headroom.py`:** cuts each holdout episode just before its first edit and samples the next turn (harness sampling, 4 samples each). A sample is `edit_ok` when its result has the same AST as one gold edit applied alone. This is a strict lower bound, since another correct fix counts as `edit_other`. The gold edits themselves grade 59 of 59.
    - **Base E4B headroom** (`e4b/results/headroom/base.jsonl`, 236 samples): `edit_ok` 8%, `edit_other` 47%, `not_edit` 35% (57 more reads, 25 commands), `edit_fail` 9%. 8 of 59 tasks had at least one `edit_ok`.
    - First full run: `sft-e4b-t6` (r16, alpha 16, lr 1e-4 cosine, 8 episodes per step, 195 steps, 1 epoch) into `e4b/data/adapters/e4b-t6-r16/`, started 2026-11-17 00:02 IST, about 9 h.
    - **Result of `e4b-t6-r16` (2026-11-17, finished 08:38 IST, 0 OOM retries after the fix below):** holdout loss 0.875, then 0.433 (step 50), 0.405, 0.395, 0.394. **Headroom got worse:** `edit_ok` 13 of 236 (6%) against base 20 (8%), 4 tasks against 8 (2 gained, 6 lost); `edit_other` 74%, `edit_fail` 20% (base 9%; mostly `old_string` not found or several matches), `not_edit` 1% (base 35%). `e4b/results/headroom/t6-r16.jsonl`.
      - **Why: it learned the teacher's note style in place of thinking.** Reasoning per sample fell from 4,683 to 352 characters on average (median output 1,094 to 193 tokens); teacher first-edit notes have a median of 380 characters. The notes are hindsight explanations by a teacher that knew the fix, so the adapter copies a confident short note, then an edit, with no deliberation. It also stopped reading more before editing.
      - **Holdout loss was the wrong proxy:** most of its drop is the model learning to predict short notes.
      - The first run OOMed at step 3 (fragmentation: 978 MiB reserved but free). `sft.py` now sets `expandable_segments`, offloads above 5,120 tokens and retries a sequence with offload on OOM.
    - Tracking: `e4b/scripts/mlflow_tail.py` mirrors a run's `log.jsonl` into a local MLflow server (`mlflow server --backend-store-uri sqlite:///data/mlflow/mlflow.db`, unit `mlflow-ui`, http://127.0.0.1:5000, experiment `pit-crew-sft`).
  - **Next: rejection sampling (STaR-style CoT training on the model's own winning thoughts), 2026-11-17.**
    - `e4b/train/headroom.py --split train --temperature 0.6 --samples 4 --skip-done` samples base E4B's first edit on every training episode (prefix up to the first edit, teacher notes as earlier thoughts), and the grader keeps `edit_ok` ones. Run `e4b/build/rs-e4b.sh` (unit `rs-e4b`) into `e4b/results/rs/e4b-t06.jsonl`.
      - `serve_local.sh ... --max-num-seqs 16` triples throughput for this (about 530 tok/s against 178 at 4; KV use about 50%).
      - At temperature 1.0 a 10-episode probe got 0 of 40 right, so 0.6. The first 94 samples at 0.6 had 13 `edit_ok` (14%), but winners cluster on easy episodes (13 from 5).
    - `e4b/train/render_rs.py`: the prefix with no loss plus the model's own winning turn (reasoning and `edit_file`) as the only target, at most 2 distinct winners per episode. `e4b/data/train/rs-holdout.jsonl` is the same built from base's holdout headroom winners (20 rows, 8 episodes), used as the holdout loss.
    - `e4b/train/sft.py` now takes several `--data` files and keeps `source: rs` rows whole.
    - **Sampling result (finished 16:46 IST, 5.3 h):** 6,368 samples, `edit_ok` 583 (9%), on 246 of 1,592 episodes; `edit_other` 44%, `not_edit` 39%, `edit_fail` 7%. Rendered: 387 rows (21 over 8,192 dropped) in `e4b/data/train/rs-e4b.jsonl`.
    - **`e4b-rs-r16`** (r16, 2 epochs, 97 steps, about 168 s per step, 16:48-21:00 IST): holdout loss (on `rs-holdout`) 0.231 to 0.162. Grad-norm spikes to about 0.47 (median 0.15) at steps 9, 34, 44 with no loss jump; under the clip.
    - **Headroom of `e4b-rs-r16`: level with base, thinking kept.** `edit_ok` 18 of 236 (base 20, t6 13), on 10 tasks (base 8: 3 gained, 1 lost); `edit_other` 141, `not_edit` 55, `edit_fail` 22 (base 22). Reasoning 5,465 characters per sample (base 4,683), median output 1,286 tokens. `e4b/results/headroom/rs-r16.jsonl`. At 59 tasks x 4 samples, 18 against 20 is noise: one round of RS on 387 rows did not move first-edit accuracy.
    - **Headroom with a LoRA at `--max-num-seqs 16` ran out of system RAM** (19 GB plus 23 GB swap, OOM-killed; 16 requests timed out first). `e4b/build/headroom-rs.sh` now uses 8 and `--skip-done`, launched with `-p MemoryMax=22G` (peak 20.2 GB).
  - **Review after RS (2026-11-17, four Opus 5.5 helpers, reports in `e4b/research_notes/2026-11-17-finetune-review/`: `gemma-google.md`, `swe-literature.md`, `audit.md`, `intel.md`; not re-checked by the lead):**
    - Training and headroom both start with the gold file on screen, so they measure only the "right lines, wrong fix" bucket. In six local E4B kaggle40 runs, 40% of failed runs edited only non-gold files (69 of 80 never opened a gold file), 18% the right file but no gold lines, 32% the gold lines with a wrong or partial fix.
    - `edit_ok` is too strict: of 40 hand-read `edit_other` samples about 10 are equivalent to gold and 7 plausible.
    - The nf4 training base is about 11% (relative weight error) from the served w4a16 weights; the w4a16 model is a re-rounding of the q4_0-unquantized checkpoint (README and 99.99% of int4 codes match).
    - Other teams' SFT showed the same thought collapse; none has a LoRA gain that held over 2+ hidden draws.
  - **Still open:**
    - Episodes end at the last edit (no check, no `submit_patch`).
    - Thoughts in training targets must look like the model's own deliberation, not teacher notes (see the result above).
  - **31B on Kaggle TPU (checked 2026-11-17, nothing run):**
    - Quota: 20 TPU hours a week, unused, reset 2026-11-21 00:00 UTC.
    - Keras presets (`keras/gemma4`): `gemma4_instruct_31b` (63.7 GB, fine-tunable). There is no QAT build in Keras.
    - The QAT-unquantized 31B exists only as Transformers (`google/gemma-4/transformers/gemma-4-31b-it-qat-q4_0-unquantized`, 62.6 GB). The Flax 31B builds are plain `-it` only. Training on the QAT base (better on E4B: holdout loss 0.875 against 1.31) needs a safetensors-to-Keras or JAX conversion.
    - TPU type: unofficial sources say v6e-8 (8 x 32 GB) as of 2026-05; older reports say v5e-8 (8 x 16 GB). Unconfirmed. The SDK enum only lists `Tpu1VmV38`, and `machine_shape` is a free string.
    - Worked examples: Kinetic's keras_hub LoRA of the 26B-A4B on v5litepod-8 (custom sharded loader), and `h2loop/gemma-tpu` (JAX, Tunix and Qwix LoRA SFT of 31B from Hugging Face weights on v5p-8, with an Orbax-to-safetensors export).

## Known issues and community findings (as of 2026-10-30; recheck the forum before relying on them)

- **Push round (2026-11-24): five helpers (GLM-5.3-Flash, then GPT-6 Luna); synthesis and lead checks in `archive/research_notes/2026-11-23-push/`.**
  - **Main challenger:** `build/k35-combo2-submission/` (validated, run on no model). It is k25 plus:
    - the issue pin (`{problem_description}`, `{hints?}`);
    - k33's backslash section;
    - a `*_test.py` / `python3 x_test.py` Verify line;
    - absl and stub lines;
    - `git log` and tree-gap Locate lines;
    - the quoted-heredoc line.

    There is no JSON-escape line and no stop sequences. The prompt is 1,641 tokens; Phase 1 is modelled at 267-278 s/task.
  - **Never use backtick `stop_sequences`:** a stop cuts generation before `<tool_call|>`, so vLLM's gemma4 parser returns no call (`gemma4_tool_parser.py:341`). The harness then nudges, and 3 consecutive nudges end the task (`agent_runner.py:784,965`). `build/k35-combo-submission/`, `k35-budgets-submission/` and `k34-sampling-budgets-submission/` carry them, so don't submit those.
  - **Keep k25's numeric budgets.** A per-call time model fits held-out runs at 7.1% MAPE (`budgets/analyze_budgets.py`). The contract writer costs about 17-30 s/task (over 285 s). Scout v2 (`build/k35-scout-submission/`) is only worth a slot if #24 is healthy and scores 12+.
  - **Queue turnaround is 24-29 h** (topics 760471, 761259), so the last safe submit is about 11-29. Pick finals by family mean, then the best-public run within each family: the public and private halves of a run likely share its environment noise.
- **Regression round (2026-11-23): why nothing since #15 came near 0.20.** Four GLM-5.3 helpers; reports and lead synthesis in `archive/research_notes/2026-11-23-regression/` (`SYNTHESIS.md`). Nothing broke:
  - **Ruled out (measured):** packaging (#15/#19/#20 byte-identical, compiled configs as intended); harness (wheelhouse unchanged since 10-12); hardware (decode 29-34 tok/s across 25 notebook runs, no trend; a slowdown big enough to explain the drop would break 12 h); the 11-18 metric patch (k25's 10 and 8 were scored before it); the 11-21 0.00 wave (signature `total_bytes` 3,230; ours 86-107 KB); board-wide drift (fresh teams kept hitting 0.20+ on our low days).
  - **Cause:** #15's 12 was a lucky draw. k25's identical files drew 12, 10, 8 (mean 10.0), the same as Budget-Fit. The per-draw SD, measured over 53 identical-file draws by many teams, is about 1.5. k29 and k32 (7, 7, sharing the JSON-escape line) are probably slightly worse on top of that.
  - **Our near-identical 31B notebook runs drew 16-17/40 nine times (SD 0.44),** so the spread between board draws comes from the scoring environment, not from coin-flip tasks.
  - **`total_bytes` from the submissions API is a free health check:** about 3 KB means the scoring run crashed.
- **Added 2026-11-18, GPU-ideas round** (three Opus 5.5 helpers, notes in `archive/research_notes/2026-11-18-gpu-ideas/`; not re-checked by the lead):
  - **k30 (`build/k30-submission/`, `k30-nocompact.md`):** root (thinking off, only tool the solver) calls k29's prompt as an `agent_tool` child, which ADK never compacts; on return without a submit the root re-calls it with "Your first call: `git diff`". Solver `max_output_tokens` 6,144. A context overflow (vLLM 400, litellm `ContextWindowExceededError`, not retried) reaches the root as a tool result, not a crash. E4B smoke on 5 tasks that compacted before: 0/5 both, compactions 8 against 0, output per call 310 against 323, peak prompt up to 21.3k. `leak_stats.py` and the dashboard expect agent name `swe_baseline_agent`. Not run on 31B.
  - **Structure (`structure.md`):** a tool-less agent makes exactly one model call; its `output_key` reply can be pinned into the next agent's prompt with `{key?}`, which compaction can't erase. Built, validated, unrun: `build/k31-repro-submission/` (one-call writer turns the issue into an assert script, solver runs it first), `build/k31-contract-submission/` (EXPECTED/CASES/NAMES/NOT lines), `build/k31-stopseq-submission/` (k29 plus the backtick stop sequences). Rejected with code evidence: any agent after the solver (the runner exits on the first final text after `submit_patch`, `agent_runner.py:851-864`), LoopAgent on an empty diff, per-phase sampling.
  - **Google-style eval set (`gstyle-eval.md`, data in `data/gstyle/`):** 26 SWE-rebench tasks (flax, penzai, mobly, timesketch, latexify, cloud-forensics-utils, picosvg, pyteal, ...) in the harness format; gold passes and empty fails for all 26 in our Docker grader on Python 3.13. Test lists are left out (SWE-rebench cuts parameterized absltest names), so the whole test file must pass. None uses absl `FLAGS`. A Kaggle run needs a ~0.9 GB dataset upload; about 4.5-5.5 quota hours per config.

- **Results of k30 and k31r (31B on Kaggle, 2026-11-18, graded locally): both fail their pass rules.**
  - **k30 (no compaction, `eval/kaggle40.txt`): 14/40** (rule: 17 or more; the k13 family drew 16-17 on these tasks). Phase 1 267 s per task (rule met), output per call 294 (k13 family about 317). 6 tasks overflowed 32k (rule: at most 5); 2 of them ended with empty patches (`rich_3105`, `rich_3718`). Peak prompt median 20.9k tokens, 24 of 40 tasks above 20k. Lost `rich_3718` (solved 9 of 9 earlier: 84 broken `edit_file` calls with no compaction, then an overflow), `fastapi_5624`, `requests_7427`, `fastapi_12942` (7 of 9 each); gained nothing rare. The root re-called the solver in 5 tasks. Kaggle's sandbox 8.
  - **k31r (one-call issue-script writer, then the solver, `build/armA-31b-done13.txt`): 4/13** (k17b, k26, k28: 6; k23: 5). The solver ran the script as its first call in 13 of 13 (rule met), but wrote 5.6 scripts per task (rule: at most 4.8; `rich_3063` 21) and Phase 1 was 437 s per task (rule: at most 350; earlier runs 318-370). 9 of 13 hit 8 min, 6 empty patches. The first script run returned an error in 11 of 13 tasks (an intended assert failure or a broken script; `fastapi_12942` imported `TestClient` from `fastapi` and invented a `Tag`), and the solver then spent calls rewriting it.
  - Lesson: more context per call (k30) and a script to start from (k31r) both cost calls and time on 31B; neither moved solves up.
- **Result of the gstyle A/B (31B on Kaggle, 2026-11-26, the 26 Google-style SWE-rebench tasks of `archive/research_notes/2026-11-18-gpu-ideas/gstyle/sound26.txt`, graded locally): k25 13/26, k35-combo2 12/26. No difference.**
  - **Per tier (k25 / k35c2):** absltest (flax, penzai, arxiv) 4 / 4 of 9; Google `*_test.py` (mobly, timesketch, latexify) 2 / 2 of 8; other Google 5 / 4 of 7; pyteal 2 / 2 of 2. Discordant tasks 3 against 2 (k25 only: flax-4002, mobly-328, picosvg-279; k35c2 only: flax-4351, latexify_py-195).
  - **k35's Google-style lines barely fired:** `python3 x_test.py` and `PYTEST_EXIT` 0 times, `git log` in 1 task, `UnparsedFlagAccessError` 0 times in either run. The quoted-heredoc line did fire (98 heredocs in 20 tasks, `python -c` 17 to 3) and halved broken `edit_file` calls (72 of 126 to 32 of 80).
  - **Timing is fine on heavy-dep repos:** Phase 1 264 s (k25) and 267 s (k35c2) per task, 124 min wall each for 26 tasks; about 5 quota hours each.
  - **The set is easier than the hidden one:** 50% solved against about 19% on the board, so it can't stand in for hidden scores either.
  - **Kaggle sandbox flaws in these runs (grading unaffected):** src-layout repos (latexify, picosvg) not importable; `mock` missing; the per-task overlay's older `typing_extensions` shadowed the image's and broke imports in 10 k35c2 tasks and 1 k25 task. Drop `typing_extensions` (and other libraries the image's own packages need) from the overlay before another run.
  - **Kernel output:** unpacking the overlays under `/kaggle/working` made the output tens of thousands of files, and `kaggle kernels output` (20 files per page, even with `--file-pattern`) never finished. The kernel now unpacks under `/tmp`. To pull only `results/` from a big output, list with `ListKernelSessionOutput` at page size 200 (1,000 is rejected) with backoff on 429.
  - Dataset `woonerv/pit-crew-gstyle` (private, 1.3 GB: tasks, snapshots, overlay wheels, `overlay_map.json`); kernels `pit-crew-gs-k25` and `pit-crew-gs-k35c2`; results in `results/kaggle-gs-<run>/results/graded`.
- **Result of k34f (31B on Kaggle, 2026-11-24, `eval/kaggle40.txt`, graded locally): k25 plus the issue pin only (`build/k34-failures-submission/`). 13/40,** against 16-17 in all nine earlier k13-family runs (expected 16.7 from the six-run per-task solve rates). Run beside `k35c2` (k35-combo2).
  - **Lost four tasks earlier runs usually solve:** `rich_3718` (6 of 6 earlier; empty patch, 12 tool calls, 8 min), `fastapi_5624` (5 of 6; empty), `requests_7427` and `rich_3278` (4 of 6). Gained nothing rare.
  - **The cause is broken `edit_file` spirals, not slower machines:** 90 edits missing `old_string` (k26 3, k17b 10, k23 51, k11 58), in 6 tasks (earlier runs 2-4; k30, also pinned, 7). `rich_3718` 37, `rich_3278` 26, `fastapi_14246` 21 broken calls. Broken calls don't use tool calls but do use time, so those tasks hit 8 min with few calls. Decode speed was 30.7 tok/s (k26 30.8) and output per step 311 tokens (k26 328).
  - **Timing:** Phase 1 280 s per task over all 40 (its first 31 tasks averaged 299 s, because the slow tasks come early in the list); vLLM up in 281 s; 195 min wall.
  - **Suspect, unproven:** the issue pin itself. Every pinned run so far (k29's 7 on the board, k30, k31r, k34f) shows more tasks with broken edits. One run, and the spirals vary a lot between runs (k23 had 51 and still solved 16), so this is a lead, not a finding.
  - **Weakened the same day by k35c2 (also pinned): 4 tasks with broken edits, 52 of its 66 in `rich_4076`, a task no run solves.** So the pin doesn't reliably cause spirals; k34f's 13 looks more like a bad run.
- **Result of k35c2 (31B on Kaggle, 2026-11-24, `eval/kaggle40.txt`, graded locally): k35-combo2 (`build/k35-combo2-submission/`). 18/40, the best of any run on this set** (earlier nine 16-17; expected 16.7). Run beside `k34f`.
  - **Gained `fastapi_14482`, solved by no earlier 8-minute run** (one of the five winnable never-solved tasks), and `rich_3063` (2 of 6 earlier). Lost only `rich_3278` (4 of 6).
  - **What it used:** quoted heredocs in 33 of 40 tasks, `git log` in 5, the `PYTEST_EXIT` test command in 2, the ＼ backslash view in 0.
  - **Timing:** Phase 1 289 s per task, just over the 285 s rule (k16 finished on the board at 297). Decode 30.4 tok/s, 8,258 output tokens per task (k17b 8,054, k23 8,260).
  - **Read:** +1.3 over the expected count. The same-day pair (13 and 18, both pinned) shows run-to-run spread is wider than the earlier nine runs' SD of 0.44 suggested, so one run doesn't prove a gain.
- **Result of k32h (31B on Kaggle, 2026-11-19, `build/armA-31b-done13.txt`, graded locally): passes all four of its rules.** k32 = k25 with `edit_file` removed; every edit is one quoted-heredoc `run_command` (assert the `old` text is unique, then `git diff`).
  - **6/13 solved** (rule: 5 or more; k11, k15, k17b, k26, k28 6; k18, k23 5; k31r 4). Gained `fastapi_14485` (now 4 of the last 4 runs) and `rich_3521`; lost `requests_7427` and `fastapi_12942` (2 of 4 to 5 of 6 earlier). No task was new.
  - **Broken calls nearly gone:** 1 malformed call in 13 tasks (a `read_file`), none in a row (rule: no task with 3 or more). Earlier runs broke about 32% of `edit_file` calls.
  - **24 edit commands, 2 failed their assert (8%; rule: at most 15%).** Both were retried and landed. `rich_3278` shows the escape problem moved, not gone: the first `old` had one backslash where the file has two; the second try matched, but the fix itself was wrong (the gold patch adds an alternative; the agent changed a character class). One edit in `rich_3470` left an IndentationError that the model saw and repaired.
  - **Phase 1 336 s per task** (rule: at most 350; earlier runs on these tasks 318-370). Output per model call 390 tokens (k17b 389, k28 434). Median first edit at call 18. 12 of 13 patches non-empty; the empty one (`rich_3063`, 16 scenario scripts on the backslash case, no edit) is the k17b failure again, not the edit tool.
  - Kaggle's sandbox resolved 3; our Docker grader 6. About 2.8 quota hours.
- **Result of k25t1 (31B on Kaggle, 2026-11-19, first 12 of `build/armA-31b-done13.txt`, graded locally): k25 at temperature 1.0, to read the reasoning.** Compared on the same 12 tasks with k11, k15 (1.0) and k17b, k23, k26, k28, k32h (0.2); script in the session scratchpad (`thinkstats.py`).
  - **6/12 solved** (others 5-6 on the same 12). Solved `rich_3063` (3 of 7 earlier runs), lost `rich_3470` (5 of 7) and `fastapi_12942`. Kaggle's sandbox 3.
  - **Faster and terser, not looser:** Phase 1 300 s per task (0.2 runs 328-346 s on these tasks), 326 output tokens per call (0.2 runs 331-398), median thought 176 chars (202-248), 7 calls over 2,000 tokens (9-13). Hedges ("Wait", "Actually") 1.65 per call against 1.37-1.39 for k17b, k23, k32h (k26 3.02). Median first `edit_file` at call 17.5, scripts 2.7 per task (lowest of all eight runs).
  - **0 of 36 `edit_file` calls broken** (k11 and k15 at 1.0 broke 20 of 40 and 39 of 61), so temperature does not drive broken edits.
  - **Tail-token slips that 0.2 doesn't show:** a `read_file` path written as `「rich/console.py」` (CJK brackets) at call 28 of `rich_3470`, which then ran out of calls with an empty patch; a `read_file` with `filepath` `":"` in `requests_7427`. 2 slips in 12 tasks.
  - **The model rarely leans on memory explicitly:** it says it can't open the linked issue (3 times) and searches instead; "I recall"-style lines never appear. In `requests_7427` it added an invented `if not getproxies_environment():` guard; in `fastapi_14485` it reached `inspect.signature(..., eval_str=True)` in 6 calls by reasoning, then fixed it.
  - **"Wait" is mostly a step marker, not forgetting** (`waits.py` in the session scratchpad; k25t1, k17b, k26, k32h, k11 on these 12 tasks): 41-46% of turns contain one at either temperature. Of 963 "Wait"/"Actually" sentences in k25t1 and k17b, about a third open a new hypothesis ("Wait, if..."), about 11% re-look at text already on screen (mostly backslash tasks), and 2% doubt an earlier step. **Real re-reads follow compaction:** reads covering lines already read are 8-13% of reads before the first compaction and 49-79% after it in every run (k25t1 10 of 85 against 19 of 29), since the summary drops tool results.
  - **The JSON-escape perception loop is the same at 1.0:** `rich_3063` spent calls 3-23 re-reading one regex line ("Wait, I see... No, it says..."), as k17b did at 0.2, then landed a working edit at call 24. `rich_3470` read in 8-25-line windows (14 reads) and never edited before the cap.
- **Aggressive round (2026-11-23; six GLM-5.3-Flash helpers, edit step out of scope; reports in `archive/research_notes/2026-11-23-aggressive/`, ranking in `SYNTHESIS.md`; nothing run on a model).** Five validated prototypes in `build/k34-*-submission/`. Top: `k34-skills`, k25 plus a `repo-scout` ADK skill whose call-1 install puts a `pc` CLI (locate, show function with callers/tests/history, tests, test, run) in the sandbox, used through `run_command`; ran end to end in our sandbox container. Then the issue pin alone (`k34-failures`), a pinned one-call contract writer (`k34-contract`), k29's hidden-set lines without the JSON-escape line (`k34-hidden-set`), backtick `stop_sequences` (`k34-sampling-budgets`).
  - **Skills run inside the sandbox but with a temp-dir cwd** (`adk_eval_core/sandbox/base.py:201-210`); the forum's "outside the sandbox" BM25 failure (topic 758854) was the cwd. Other 0.00 causes: snake_case names, broken SKILL.md frontmatter, list arguments (vLLM 0.19.1's gemma4 parser freezes on a list item containing `]`, topic 760830). Topic 758547 (skill bundle 0.00 on the scorer, fine locally) is unexplained, so keep the standard tools beside any skill.
  - **Board:** the 0.29 was an exploit, rescored 2026-11-18; top is 0.24 (16 teams). Idris's controlled LoRA test: 23/66 with his adapter against 33/66 without. A 2026-11-21 wave of 0.00 scores had tiny `total_bytes`; ours (#20, #22, #23) are normal. A null `eval_config` value crashes the scorer (topic 760140). Last safe submission about 11-29/30.
  - **Failure buckets on the 29 winnable tasks, per 40:** never edited 4.0 (seven structural tries failed), partial fix 3.2 (missed places in files already read 31 of 32), misread issue 2.6 (83% compacted against 54% of solves), wrong place 2.4. 6 to 8 min cut wrong-file failures from 3.11 to 0.90 per 40.
- **Creative round (2026-11-20; five Opus 5.5 helpers, reports and prototypes in `archive/research_notes/2026-11-20-creative/`, wiki view `wiki.html`; nothing run on 31B).** Two ideas were tested locally on E4B the same day:
  - **Backslash view, `sed -n 'a,bp' f | sed 's/\\/＼/g'` (each backslash shown as fullwidth ＼, 1 Gemma token, passed through unescaped): E4B copied a backslash line into a k32-style edit correctly 23 of 50 times, against 8 for `read_file` and 11 for plain `sed`** (`perception/probe2.py`, `perception/probe2-results.md`; paired against `read_file` 17 wins to 2; lines with 3+ backslashes 9/22 against 2/22). Real k25 system prompt, tools and sampling, thinking on; graded by running the command on a copy of the file. The edit template must decode in its fixed lines (`s = p.read_text().replace('\\', '＼')`, `old`/`new` normalized to ＼, write back with `.replace('＼', '\\')`), since E4B drops a `.replace` suffix on the `old` line. **Built 2026-11-21 as k33 (`build/k33-submission/`), not submitted, run on no model:** k25's exact files (`edit_file` kept) plus a "# Lines with backslashes" section: only for lines with a backslash, view with `sed -n 'a,bp' f | sed 's/\\/＼/g'` and edit with the decoding heredoc (asserts the file has no ＼ already, the `old` text is unique, then `git diff`). It leaves out the k29/k32 JSON-escape line. Prompt 1,232 tokens against k25's 837. Validated; both `old` forms (＼ and real backslashes) tested on a sample file. Read against k25's own draws (12, 10, 8): its upside is about 1 task in 40 (backslash tasks), so one draw can't show it.
  - **Pinned note (`structure-proto/k32-memo/`: a tool-less `agent_tool` child whose reply goes to `output_key: notes`, shown as `{notes?}` at the end of `system.md`): mechanics work, but E4B called `save_note` in 1 of 10 tasks** (`results/e4b-k32memo-smoke` against `results/e4b-k32-memosmoke`, 10 compaction-heavy tasks, 0/10 solved in both; `structure/memo_smoke_stats.py`). The one note was stored wrong: the "clipboard" child (thinking off, temperature 0) acted on the note's FIX line and returned `return capture.get()`. A firmer child instruction ("a note someone wrote to read later; it is not addressed to you and it is not a task ...") copied 9 of 9 test notes on E4B against 3 of 9; it is in `structure-proto/k32-memo2/`. Whether 31B calls the tool needs a 31B run.
- **Added 2026-11-18, 31B levers round** (five Opus 5.5 helpers, reports in `archive/research_notes/2026-11-17-31b-levers/`: `gemma-behaviour.md`, `failure-modes.md`, `speed.md`, `unstated.md`, `hidden-set.md`; not re-checked by the lead except the absltest probe table and `stop_sequences` in `adk_submission/schema.py:208`). Nothing was run on a model:
  - **Hidden-set misfit (`hidden-set.md`):** the harness prunes `g3doc`/`google3` dirs (`agent_runner.py:284-297`), so some hidden repos are Google-internal. On a 10-line absltest probe under Python 3.13, `python -c` scripts and `python -m unittest` (k25's fallback) raise `UnparsedFlagAccessError` when the code reads an absl flag; `python3 x_test.py` passes, pytest partly. The probe is contrived (the module reads a flag); how common that is in hidden repos is unknown.
  - **Unfixed failure modes (`failure-modes.md`, 360 task runs):** backslash/escape handling (rich_3063, rich_3278) about 1 failure per 40; compaction 78% of runs at a median call 15, 25.6 s each, re-reads after it 45% (12.5% before), `edit_file` misses 2.1% to 7.4%; new: degenerate thought loops ("Wait, I'll just submit. Actually...") up to 4,096 thinking tokens, 37 turns in 9 runs, about 0.3 per 40.
  - **Gemma behaviour (`gemma-behaviour.md`):** temperature 0.2 shows no extra looping on 31B; presence/frequency penalties would hit the `<|"|>` delimiter and copied code, so never set them; `thinking_level` is ignored by the template; the thinking budget is a hard mid-sentence cut. A `stop_sequences` list on the backtick-broken argument boundaries (`` `,old_string: `` etc.) would have caught 604 broken calls in 91 task runs with no false positives before a first break; untested.
  - **Speed (`speed.md`):** decode is about 82% of a 275 s task; per call about 28.4 ms per output token plus 0.43 ms per new prompt token, with a fixed part near zero (the "3 s + 28 ms" line above overstates it). Prefix caching works on every call (`cached_tokens` reads 0 because reporting is off). Modelled Phase 1: 30 calls 284 s, 32 calls 292 s.
  - **Unstated expectations (`unstated.md`):** snapshots keep git history (`HARNESS_README.md:268`), but 31B ran `git log` 47 times in 655 traces. About a third of "test wants unstated behaviour" failures are findable in the repo; a `git log -n 8 -- file` line in Locate is worth about +0.3 per 40.

- **Added 2026-11-12** (helper report `archive/research_notes/2026-11-12-next-levers/fable.md`; the lead re-ran its E4B breakdown and re-counted the wrong-file runs from the patches):
  - **Kaggle's TPU quota is separate and unused:** `kaggle quota` shows 20 h a week next to the 30 GPU hours, same reset (2026-11-14 00:00 UTC). It can train a LoRA: `keras/gemma4` on Kaggle Models has `gemma4_instruct_31b` and `gemma4_instruct_4b`, Flax builds exist under `google/gemma-4`, and one team trained a 31B LoRA with Keras on a TPU and exported it to PEFT (topic 751596). Their adapters lost to their own baseline (38 of 98 held-out tasks against 31, 37, 31).
  - **It removes training cost only.** A 31B adapter still needs about 15 GPU quota hours of evaluation, still decodes 11-30% slower against the 12 h limit, and no team has made one beat its prompt-only config. 31B LoRA stays a no-go.
  - **For E4B it makes a LoRA free end to end:** train on TPU, evaluate on the local 5060, and E4B has time to spare for the decode tax (about 11 calls per task). Training on Kaggle also avoids the unanswered question about competition data on Colab.
  - **The unquantized checkpoints exist on Kaggle:** `google/gemma-4/transformers/gemma-4-31b-it` and `gemma-4-e4b-it` (plus `-qat-q4_0-unquantized` builds).
  - **E4B's biggest failure is editing the wrong file, not `edit_file` misses** (`e4b_anatomy.py` on `e4b/results/e4b-k11` and `e4b/results/e4b-k12`, 40 tasks each): of 34 and 35 failed tasks, 13 and 15 edited only files the gold patch doesn't touch (31B k26: 4 of 23), 16 and 16 edited a gold file with a wrong or partial fix, and 5 and 4 landed no edit. About 4 in 10 edits do miss, but only a quarter of the misses carry copied escapes, and the harness's "unescaped" match tier already rescues 9-10 edits per run.
    - So an adapter that only fixes edit mechanics is worth about +1 of 40 public tasks at best; fixing localization about +3.5 (E4B solves about 25% of the tasks where it edits a gold file).
    - Cheaper test first: k21/k22's locator-then-fixer tree on E4B, locally (it failed on 31B on time, which E4B has).

- **Added 2026-11-11, research round** (five Opus 5.5 helpers, one DeepSeek V4.1, one GPT-6 Luna; report in `docs/research-2026-11-11-solve-more.html`, notes and scripts in `archive/research_notes/2026-11-11-solve-more/`. Checked by the lead: the first-attempt counts, the `agent_tool` compaction gap in ADK's source, two of DeepSeek's trace counts, Luna's simulation. The rest is the helpers' work, not re-checked):
  - **No lever worth more than about +1 task of 58 was found.** Every size below is a guess until a 31B run.
  - **Arm A (the prompt bundle) was run the same day as `k28`: no gain on 13 hard tasks, more scripting.** See the nineteenth round in "Results".
  - **The first fix attempt decides the run** (`firstedit.md`; 162 runs of 18 flip and winnable tasks, nine runs, hand-judged against gold): a first attempt matching the gold fix solved 50 of 53; any other first attempt 2 of 73; no edit 0 of 36. The first attempt is the final patch in 108 of 126 runs, and no partial attempt ever added the missing places.
    - Why the 73 were wrong: 27 the test wants behaviour the issue never states, 14 one of several places, 5 a missed case, 10 misread issue, 10 wrong layer (7 of them never ran the issue's scenario through the public API), 4 edit mechanics, 3 never read the code.
    - Within a task, solved and failed runs look alike before the edit (whole-function reads, reading tests, repro, caller greps, thought length, compaction).
    - On reading, fastapi_11355, fastapi_14246, rich_3468 and rich_4076 look unwinnable, leaving 5 winnable never-solved tasks: fastapi_14371, 14448, 14455, 14482, 14485. rich_3468 is not multi-place (two of its four gold hunks are reformatting).
  - **Harness facts** (`harness.md`, with `file:line`):
    - **Compaction never runs inside an `agent_tool` child:** the child gets its own `Runner` without the `App` (`google/adk/tools/agent_tool.py:241-249`, `runners.py:1429-1431`). Prototype of a wrapper that calls a `solver` child once: `archive/research_notes/2026-11-11-solve-more/harness/proto-nocompact/` (compiles, never run on a model). Rebuilt traces say 7-11 of 40 runs would overflow 32k without compaction, at model calls 16-29.
    - **Compaction also erases the task message** (everything except the last 5 events), and the summary is written at temperature 1.0 with thinking on. The trigger uses vLLM's measured prompt tokens, so a longer system prompt brings it earlier (about 820 tokens per call; a 1,500-token example costs about 1.8 calls).
    - `{problem_description}` at the end of `system.md` keeps the verbatim issue through compaction (median 115 tokens). **Any other `{identifier}` in a prompt raises on every model call.**
    - Submitted `.py` runs only as ADK skill scripts, inside the sandbox. Skill names must be kebab-case: a snake_case name passes `validate_directory` and fails compilation on every task (a likely cause of the forum's 0.00).
    - `stop_sequences`, `seed`, the penalties and `top_k` reach vLLM; `tool_config`, `response_schema`, `candidate_count`, `logprobs` are rejected, and no `tool_choice` is ever sent, so tool calls can't be forced. Named callbacks are ignored silently, not an error. There is no shared time pool across tasks.
    - The helper says tool results reach the model JSON-escaped once, not twice. Not re-checked; the "twice" lines above stand until someone does.
  - **Tool form** (`toolcalls.md`, DeepSeek, 360 task runs): broken calls cost 9.8 s per task (3.7% of agent time). In 2 runs a fix that passes when graded sat in a broken `edit_file` call. `read_file` beats bash reads. `python3 - <<'PY'` had 0 SyntaxErrors in 35 uses against 54 in 259 for `python -c`. 65 runs called `submit_patch` more than once (one 39 times). 127 of 2,730 searches were cut at 5,000 chars.
  - **Forum and board** (`intel.md`, 138 of 326 topics read):
    - No public config has a measured mean above our k13 family's 11.0 (Idris v24: 11.5 over 4 draws, 10.7 without the author's own pick).
    - **Hosts: distillation from other models is allowed under their licence terms** (topic 742807), and **every submission runs all ~120 tasks** (topic 746008), so its private score is already fixed and its public score says little about it.
    - Other teams' board draws at thinking 1,024-2,048 are level with 4,096 (about 9 draws over 3 configs), which conflicts with our k9.
    - The small-model bonus entry must be one of the two final picks; top is one draw of 7 tasks. Not a target.
  - **LoRA: no-go** (`lora.md`): about 7% chance of +1 task; at an 11-30% decode penalty the call cap would have to fall to 16-24; one attempt costs 28-35 quota hours.
  - **Draws:** only two submissions count, so further draws of the incumbent add nothing. Challengers are free options if each gets 3 or more draws and finals are picked by config mean. Stand pat is worth +0.87 private tasks (better of two); 3-4 challengers +1.0 to +1.45 when 5-10% of ideas are truly +2 (`synthesis/checks.py`). Luna's `strategy/simulate.py` overstates this (it gives challengers extra private variance), and its "first-edit quality not confirmed" came from a line-overlap proxy.
  - **Odds on the public board in 18 draws** (SD 1.56): at a true mean of 11, 96% to show 0.22, 64% to show 0.24, 0.4% to show 0.29; at 13, 20% to show 0.29.

- **Added 2026-11-11** (three Opus 5.5 helpers: harness source, trace replay, forum and datasets; their numbers were not re-checked by hand. Scripts and outputs in `results/anatomy/late-edits/`):
  - **Edits rejected after the budget ran out are not where the points are.** 9 runs x 40 tasks (k11, k15, k16, k17b, k18, k20, k21, k23, k26): 53 task runs had a rejected edit, 51 of them failed. Applying the rejected edits to each run's final tree and grading in Docker rescued 5 of the 51 (4 flip, 1 winnable-never, all with an empty real patch). That is about 0.4-0.6 tasks per 40.
  - **A higher cap can't pay for them:** modelled Phase 1 per task is 281 s at 28 calls, 286 at 32 (k16 measured 297), 292 at 34, 308 at 40, 351 with the clock only. k16 at 32 calls still had 4 runs with rejected edits.
  - **Gemma edits when the count reads 0, not when the warning appears:** chance that the next call is an edit, for unedited runs, is 7-8% at 14-10 calls left, 12-20% at 7-1, and 50% at 0 (n=42). k20 (24 calls) shows the same.
  - **The loss is the search-and-read loop after the gold lines are on screen** (median call 5 in the failed runs with a rejected edit): 11.9 searches per run against 4.3 in uncapped solved runs, and 4.4 of them are `grep -n` inside a file already found, just to get line numbers. About 3.9 calls per run are plainly redundant. On the same task, late runs make 11.6 reads and 9.1 searches before the first edit against 7.2 and 5.0.
  - **Mergeable calls:** 948 of 4,915 calls before the first edit were a grep followed by a read of the hit file, or back-to-back reads of one file: about 3 calls per run that one `git grep -n -A60` or `sed -n` command could replace. Untested.
  - **After the cap:** a median of 4 more turns and 41 s per capped run (16.5 s per task over all runs). Lowering `max_turns` would cut solved runs (broken-edit loops that recover late).
  - **Harness facts** (paths under `.venv/lib/python3.12/site-packages/`):
    - Once the budget is spent every counted tool is refused (`swegemma/context.py:471-483`) and nothing can write to the workspace, so a late edit can never land.
    - `submit_patch` stores the diff at that moment; a later edit would not be in the patch (`swegemma/harness/agent_runner.py:1048`). No trace shows this costing a task yet.
    - `max_tool_calls` has no clamp in swegemma. The schema has no per-agent call limit, planner, `output_schema`, tool-description override or `extra_body` (`adk_submission/schema.py`, `extra="forbid"`). Per-agent generation config is honoured.
    - A failing command returns its output twice (`error_message` and `details`), about 2.7% of tool-result characters.
  - **Forum and datasets (others' claims):**
    - Board 2026-11-10 18:13 UTC: 5,294 teams; 0.29 (1), 0.24 (12, median 24.5 submissions), 0.22 (76), 0.20 (424; we are rank 509).
    - Budget-Fit's identical files now average 10.0 over 22 draws. Our k13 family has drawn 11, 11, 10, 12 (mean 11.0), above every public config with 3 or more draws.
    - Dataset `chabliboler/gemma4-agent-first-edit-evidence`: runs restarted from just after the first edit resolve 0.85 when that edit came from a winning run and 0.22 from a losing one, so the first edit's quality decides, not its timing. Their scout-then-editor tree, case listing, three-designs and verify gates all lost; more calls or time was null.
    - Call caps on the hidden set: 40 calls / 5 min drew 9, 9; 40 calls / 8 min ran past 12 h. The public "LB 0.24" files rerun by others drew 8, 10, 10, 9 and one 12 h timeout.
    - A lean config with heredoc edits instead of `edit_file`, thinking 256 and 25 calls drew 12 and 9 (`navyadevadiga/gemma4-swe-agent-t8-static`). Thinking 1,024 on Budget-Fit drew 11.
    - The compaction summary call reportedly runs at temperature 1.0 whatever the submission says (topic 753225).
  - **k27 (2026-11-11, not submitted, no 31B run): k25 plus two command templates.** Locate shows the whole function with `grep -A80 "def name" path/file.py` after the `git grep -n` and asks for 150 lines per `read_file`; the pytest example ends in `2>&1 | tail -n 40`. Files in `build/k27-submission/`; `submission/` still holds k25.
    - E4B smoke against k25 side by side (`e4b/results/e4b-k25-smoke`, `e4b/results/e4b-k27-smoke`, `build/smoke-k27.txt`, 10 flip and winnable tasks, 8 min / 28 calls): the templates were barely copied. `grep -A` appeared in 1 of 10 tasks (as `grep -A 20`, twice), and `| tail -n 40` on 2 of 11 test commands. Median `read_file` span 51 lines against 46.
    - Solved 1/10 against 3/10 (`fastapi_14463` and `rich_3905` flipped; E4B noise). Calls per task 10.5 against 11.9, first edit at call 5.5 in both, searches before the first edit 1.5 against 2.2.
    - Output per model call 458 tokens against 386, but one k27 task (`rich_3953`) wrote 15,771 tokens and hit 8 min; without that task it is 423 against 432.
    - E4B edits by call 5-6 and uses about 11 calls, so it never shows the search-and-read loop the templates target. Whether 31B copies them needs a 31B run.
  - **31B copies command examples from the prompt and mostly ignores prose about how to work** (ten Kaggle runs, share of tasks using a command at least once):
    - When the prompt's search example changed from `grep -rn` to `git grep -n ... | head -20` (k13 on), `git grep` went from 0% of tasks (k1, k2, k11) to 57-78% (k15-k26), `grep -r` fell from 90-93% to 23-45%, and `find` from 40-55% to 5-15%. `git ls-files` went from 0% to 20-33%.
    - The prose rule "read about 150 lines around each match" (k2, k11) moved the median `read_file` span only from 31 lines to 41, and reads of 100 lines or more from about 12% to 23%.
    - So E4B's weak uptake of k27's templates understates what 31B would likely do. Untested on 31B.
  - **What k27's `grep -A` template can save on 31B:** the k13-family runs make 2.3-3.2 greps inside one known file per task, and 54-65% of them are followed straight away by a `read_file` of that file. That is about 1.5 mergeable pairs per task. k27 now uses `-A60` (was 80) to keep the output near a normal read.
  - **Reading tests before editing is not a lever:** about 0.9 calls per task go to test files before the first edit, in every run. The harness's task message does tell the model to "inspect existing codebase conventions and test files before making edits" and to verify with "targeted tests or inline assertions" (`swegemma/harness/agent_runner.py:397-411`); a submission can't remove that text.
  - **`thinking_budget` 2,048 would trim at most 8.2% of output tokens** (183 of 8,524 model calls think past it, in the eight 8-minute runs). 50 of those 183 calls end in an `edit_file` and 59 are in solved runs, so the cap would cut thoughts that precede edits, as 1,024 did in k9. Not worth trying without a 31B run.

- **Added 2026-11-10** (GLM round 3 on pacing, `archive/GLM-Research/round3.md`, checked against the traces):
  - **The harness's `budget_warning` is the only mid-run text a submission controls** (`swegemma/tools/base.py:47-69`): a `budget_warning` key added to every tool result once 10 or fewer calls remain, when `max_tool_calls` is 20 or more. Text: "Only N tool call(s) remaining (U/M used). Finalize your edits and call submit_patch soon." Session state is never updated mid-run, `LoopAgent` can't exit early without a Python tool, and the schema has no `static_instruction`.
  - **Gemma reacts to the warning, but less than GLM's "doubles" says.** GLM compared hazard before and after the warning within a run, which mixes in call position. Matched by call position (first `edit_file` attempt per call among runs not yet editing): calls 14-17, 0.071 with the warning (k20, 6/85) against 0.039 without (cap-28 runs, 16/414); calls 18-21, 0.070 with it (cap-28, 24/345) against 0.056 without (k16, 4/72). Small samples, roughly 1.3-1.8x.
  - **Reads are anchored on grep hits:** of 2,786 `read_file` calls, 40% hit the 150-line cap and 41% are under 50 lines; reads after a grep start a median 6 lines above the hit.
  - Its ranked ideas: rules keyed on the `budget_warning` text instead of call numbers (C1), reads sized from the hit line (C2), then 20 calls so the warning fires at call 10, only if C1 shows an effect (C3).

- **Added 2026-11-10, later** (traces of the six cap-28 runs k11, k15, k17b, k18, k21, k23 unless noted; forum read the same day):
  - **k25's "5 or fewer left" line may cut off solving edits.** 13 of 100 solved task runs landed their last successful `edit_file` in calls 24-28 (5 of them their first). In the last five calls of call-capped runs, 61% of calls are `read_file` or searches, 18% successful edits, 3% tests. `build/k26-submission/` rewords the line: stop reading and searching, make the edits the fix still needs, one check only if none was run, then `submit_patch`. Not run on 31B, not submitted.
  - **Commands cost nothing on public tasks:** the longest of 3,884 `run_command` calls in the eight 8-minute runs took 9 s, and commands are 0.7% of agent time. `timeout_seconds` is irrelevant there.
  - **Calls bind, not time:** 126 of 320 task runs hit the call cap, at a median of 298 s of 480. 47 of them never edited, and 35 made their first `edit_file` attempt after the budget was spent.
  - **Tests are rarely the check:** after the last edit, 12-36% of runs ran a test and 46-66% a repro script.
  - **First broken `edit_file` calls** (23 in 320 task runs) carry literal `\n` escapes in `new_string` in 13 cases, against 17% of good calls. Too few to act on.
  - **`write_file` on 31B was harmless in `lb024`** (6 calls, all scratch files under `/tmp`), but 0 of 129 public gold patches create a file, so there is still no reason to register it.
  - **Forum:** a team reran the public 0.24 bundle unchanged and drew 0.17 (topic 757588). Board on 2026-11-10: 5,250 teams, 0.29 (1), 0.24 (11), 0.22 (74), 0.20 (416), median 0.15. Kai's team (topic 756607) reports a one-line prompt fix that cut broken-edit retry loops on 31B, unpublished, and their draw with it scored lower.

- **Added 2026-11-09** (checking GLM's report in `archive/GLM-Research/index.html` against the wheels and traces):
  - **Gemma's chat template sorts tool arguments alphabetically** (`dictsort` in `chat_template.jinja`; seen in E2B/E4B, and GLM's round 2 fetched `google/gemma-4-31B-it`'s template and found the same). That covers both the tool declarations and the model's own earlier calls re-rendered in the history. So the model sees `edit_file` as `filepath`, `new_string`, `old_string` everywhere, though swegemma declares `old_string` first. That is the likely reason it writes `new_string` first (804 of 851 calls), and a prompt line asking for `old_string` first works against every example in context.
  - **No `run_command` has ever hit the 240 s timeout** in the 8-minute Kaggle runs (k11-k23: no "Command timed out" in any log). Lowering `timeout_seconds` buys nothing on public tasks.
  - **The locator's ISSUE line is small:** in the k22 E4B smoke it was 200-700 characters (about 50-200 tokens) of 755-3,426-character reports. k21, with no ISSUE line, was already at 320 s per task, so its time went to the locator's 18 calls, not to the report.
  - **The schema has no per-agent call limit** (only `LoopAgent.max_iterations`); `max_tool_calls` is shared by every agent in the tree. A locator's call count can only be bounded by its prompt.
  - `{problem_description}` (and `{hints?}`) templating in any agent's `instruction` is real: swegemma seeds both into session state (`agent_runner.py:676`), and `agent_tool` children inherit the state.
  - **A malformed `edit_file` call doesn't use up `max_tool_calls`.** ADK's `FunctionTool` rejects a call with a missing parameter before invoking it (`google/adk/tools/function_tool.py:179-189`, "You could retry calling this tool..."), and swegemma counts a call only inside the tool wrapper (`swegemma/context.py:check_budget`, called from `tools/base.py`). So only `max_turns` (80) or the clock stops a run of broken calls.
  - **Once an `edit_file` call breaks, the next one almost always breaks too:** 367 of 389 times (0.94), against 11 of 602 (0.02) after a good one (15 Kaggle runs, k1-k23).
    - 19 task runs ended in 3 or more broken edits in a row (up to 68). 9 of them still solved, because the model eventually wrote the edit through `run_command` (a heredoc or `sed`) after about 15-20 broken calls (e.g. fastapi_5624 in k11, k15, k23).
    - In k20, fastapi_5624 never escaped: 68 broken calls, the 80-turn limit, an empty patch.
    - E4B almost never breaks this way (0-10 broken calls per local run), so a fix can only be tested on 31B.
  - **Restating file contents is not a cost on 31B:** about 2% of output tokens, the same in solved and failed runs (GLM round 2, `archive/GLM-Research/round2/t4_restatement.py`).

- **Added 2026-11-06** (forum, public datasets, and our traces):
  - **Every `edit_file` call missing `old_string` has one shape:** the model closes the previous string argument with a backtick instead of the gemma4 string delimiter, so the parser swallows `` `,old_string: `` into that value (forum topic 756051 sees the same). Across 12 Kaggle runs (k1-k3, k7-k11, k15-k18): 229 of 1,080 `edit_file` calls and 115 of 3,438 `read_file` calls (`filepath` ending in `` `,start_line ``) broke this way, and 0 of 4,784 `run_command` calls, which take one argument.
  - **It wastes calls, not solves:** the 19 task runs with 5 or more such calls solved 13; clean runs of the same tasks predict 13.7.
  - **Gemma writes `new_string` before `old_string`** in at least 804 of 851 complete `edit_file` calls (the other order: 8), so `old_string` usually follows a long code string.
  - **`include_thoughts: false` is supported but too slow:** `adk_submission/resolvers/generation.py` then strips thought parts from the history and from outgoing messages. #13 tried it and ran past 12 h, since the model then writes about twice as many tokens per call (see "Kaggle submissions").
  - **Leaderboard (2026-11-06):** top still 0.29 (Yurnero); 9 teams at 0.24, up from 6 on 10-30, most of them submitting on 11-05.
  - **LoRA scores 0.00 for at least one team** whose same files without the adapter score 0.18 (topic 755677; rank 16 and rank 4 adapters).
  - **An independent 110-run study found 20 interventions flat** (dataset `frankjcarmona/gemma4-agent-noise-study-results`, 216 SWE-rebench and OOD-45 tasks, 31B): prompt rewrites, thinking 1,024-4,096, temperature 0, 40-50 calls, stricter verification, LoRA SFT and KTO, distillation from a 27B teacher, retrieved repair notes, oracle pre-fix code, picking between two finished patches (57% right, chance). Moving the edit deadline to call 8 hurt (p = 0.02). Their byte-identical zips drew 0.18, 0.13, 0.13.

- **Added 2026-11-05** (checked against the wheel's source and our traces):
  - **Compaction drops tool calls and tool results from the summary.** `LlmEventSummarizer._format_events_for_prompt` in `google/adk/apps/llm_event_summarizer.py` keeps only `part.text`, so the summariser sees the task, the model's text and (a guess from `include_thoughts: true`) its thoughts, but no file contents or edits (forum topic 754783). Only the last events survive verbatim. It is set on the ADK `App`, so a submission can't change it.
  - **Compaction often fires just before the first edit:** across k11, k15, k16 and k17b (160 task runs), compaction before any successful `edit_file` solved 17/81, against 51/79 otherwise. Hard tasks run longer, so this is at least partly confounded.
  - **Edits miss somewhat more after compaction, far less than first counted:** `edit_file` calls with an `old_string` failed to match 5 of 135 times before the first compaction and 17 of 211 after (same 160 runs, corrected the same day). The first count, 43 of 236, wrongly included 26 calls rejected with `BudgetExceeded`, and k18's fallback and re-read rule were built on it.
  - **The bigger waste is a first edit that comes too late:** in 13 of those 160 runs (17 of 200 with k18), the first `edit_file` attempt came after the 28 calls had run out, and none solved. Only 6 of the 160 had real edit failures with no edit landing. The `edit_file` failed columns in the earlier tables include these rejections.
  - **Late editing isn't caused by not finding the file** (k11, k15, k16, k17b, k18; 200 task runs, 185 whose gold patch changes a source file): 162 of the 185 had read a gold file by call 10, including 22 of the 32 with no successful edit, and 146 of 153 first successful edits landed in a gold file. A first edit attempt by call 10 solved 60/77, at calls 11-15 10/20, at calls 16-28 13/71, though easier tasks get edited sooner. On the 15 tasks with both early and late runs, early solved 69% against 53%.
  - **The model has no call counter before `budget_warning`:** 18 of 200 task runs called `get_status`. The warning first appeared at call 18 with 28 calls and call 22 with 32, matching the harness README's rule (budget of 20 or more, 10 or fewer calls left), so `max_tool_calls: 20` should fire it at call 10 (not yet run). The chance of a first edit rose from about 3-4% per call before the 28-call warning to about 12% after, but tasks near the cap are also running out of options, so this isn't proof.
  - **What fills the history:** before the first compaction, tool results are about 62% of the history and `read_file` alone about 37% (rough estimate from characters, median 14 calls).
  - **A tool-parser bug can freeze vLLM for the rest of a run:** a tool call with an array argument whose bare element contains `]` loops forever in `_parse_gemma4_array`, and every later task then scores 0 (topic 753973). 0 array arguments in those 160 task runs.
  - **8,192 `max_output_tokens` doesn't bind:** the longest of 8,186 model calls across 11 Kaggle runs was 5,802 tokens, while 16,384 would reject prompts on 2-6 of 40 tasks (largest prompt seen 19,634).

- **Added 2026-10-30** (public notebooks and datasets, pulled and read as text):
  - **Leaderboard (2026-10-30):** 4,171 teams. New top 0.29 (17 of 58, team Yurnero, 18 submissions, no public notebook). 6 teams at 0.24, 54 at 0.22, 241 at 0.20, 606 at 0.18 (us, rank 896). Median submissions: 16 for teams at 0.22+, 11 at 0.18-0.20, 6 at 0.15-0.17.
  - **One prompt family has public draws above 10:** Idris's "contract" prompt (dataset `muhammedidris28/gemma4-agent-runs`, Apache-2.0, with a version-to-score ledger and per-task run logs). v19 drew 11 at temperature 0.2, v24 (same prompt, temperature 1.0, top_k 64) drew 14. `davis0178/gemma-4-agent-baseline` uses the same prompt plus an "Ending the session" section, temperature 0.2 and `timeout_seconds` 300, and reports 13 (possibly a best-of-several). Mean of the three about 12.7, against Budget-Fit's 10.0.
  - **What that prompt has and ours (k13) doesn't:** the grading spelled out ("a correct source diff scores the task even if your local test was red or you never ran a test"); a hard verification count ("one check, one repair, then submit", even when red, with `python -c` allowed as the one check); reasons attached to rules ("runs that are still only reading after 12 calls almost never succeed"); a contract list before any tool call; one `git grep` plus one follow-up; reads capped at 120 lines; "if `get_status` shows under 90 s, submit"; "never conclude the code is already correct".
  - **Temperature is not the lever, in either direction.** Idris credits 0.2 to 1.0 for 11 to 14; our #9 went 1.0 to 0.2 (with other changes) for 9 to 11. Both are single draws.
  - **On public tasks the family looks no better than ours:** on tasks shared with `eval/kaggle40.txt`, our k11 solved 6/13 and 7/17 against Idris's v19 5/13 and v20_base 3/17.
  - **Not levers for us:** `write_file` (all three top bundles register it, but 0 of 129 public gold patches create a file); tool calls after `submit_patch` (about 2 s per task in k11); graph tools.
  - **Forum (topic 752848):** another team found "Gemma 4 behaves similarly no matter what the system prompt", which matches our runs.

- **Added 2026-10-27** (details and sources in `reports/Pit crew gains flaws and pathways.md`):
  - **Leaderboard (2026-10-26):** 3,857 teams, median 0.15, nobody past 0.24 (the same 4 teams since 10-08). 50 teams at 0.22 or more, up from 39 on 10-25: more draws of the same recipe, not a better one.
  - **No public config averages more than about 10 of 58.** Every notebook at 0.17 or more since 10-20 forks the same recipe (31B, temperature 0.2, 8 min / 28 calls / 240 s, thinking 4,096).
  - **Half our 31B losses are empty patches** (47 of 96 unsolved runs in k1-k3, k7, k8, k10), and 43 of those had read a file the gold patch changes. Runs that never edit solve 0 of 45; a first edit by call 12 solves 39 of 52.
  - **Reproduce scripts take about 31% of agent time,** and Gemma writes them even when the prompt doesn't ask (27% in `lb024`).
  - **Our Kaggle notebook runs don't test the agent's own edits on src-layout repos.** The subprocess sandbox sees the image's installed packages, so in `requests` tasks the agent's repro and tests imported the installed `requests`, not its edited copy (k2 `requests_7315`); fastapi tests ran against the image's pydantic and starlette. Forum topic 752672 found the same. Solve counts are unaffected (regraded in Docker).
  - **`eval/kaggle25.txt` regresses to the mean:** it was picked from k1's results, and later runs average 6.7 on the 10 tasks k1 solved and 2.2 on the 15 it failed. 11 of its 25 tasks were never solved in 11 runs.
  - **Stray files and SyntaxErrors don't predict solves** within a task. Empty patches, the first-edit call, and timeouts with no edit do.

- **Added 2026-10-25** (details and sources in `docs/research-2026-10-25-top-teams-and-model-class.md`):
  - **The 0.22-0.24 teams run the public recipe and submit more often.** Teams at 0.24 have a median of 17 submissions, at 0.13 a median of 4. Of the 13 public notebooks whose settings we could read, 11 use one 31B agent at temperature 0.2, thinking 4,096, 8 min / 28 calls / 240 s, and a Budget-Fit-style prompt. No sub-agents, skills or LoRA.
  - **Identical files vary by about 1.4-1.8 tasks per draw (SD).** Budget-Fit's files drew 10 10 11 9 11 10 11 8 11 9 (mean 10.0). Budget-Aware v2 drew 13 (0.22) once and averaged 9.25 over 8 draws. The "LB 0.24" notebook's files average 9.33 over 3. Public file sets average 9.25-10.0 (source: dataset `dariushafshar/gemma-4-agent-public-config-draws`).
  - **Noise alone covers the top of the board.** A simulation with every team at 10+ tasks running a mean-10 config puts 56-234 teams at 14+ tasks; 4 are there.
  - **Our two draws (7, 8) average 2.5 tasks below Budget-Fit** (z about 2). Suspects: our 6 min cap (hidden tasks are harder and, by one team's measure, 1.6-1.8x slower, so the cap binds more there than in our local runs) and the reproduce step, which Budget-Fit doesn't have. Temperature tied in every test.
    - **#7 at 8 min drew 9**, closing about 1 task of the gap (see "Kaggle submissions"). The reproduce step is the remaining suspect.
  - **Stronger models gain little in this harness:** Qwen3.6-27B leads Gemma 4 31B by 25 points on SWE-bench Verified (77.2 vs 52.0, Qwen's scaffold), but solved only 59/123 against 54/124 in this harness (forum topic 747168). On fresh tasks (SWE-rebench) Qwen3.6-27B falls to 31.2%.
  - **Choose final picks by mean over draws.** Public luck doesn't carry over to the private half. Separating two configs takes about 11 draws each for a 2-task difference, or 6 for 3 tasks.

- **Added 2026-10-24:**
  - **The final private score is the better of a team's two picks** (host, topic 752220). A second pick has no downside.
  - **A $10,000 small-model bonus** goes to the best E2B or E4B submission among teams' final picks (topic 751104). The hosts' daily board (`ryanholbrook/gemma-4-developer-agent-small-model-leaderboard`) had 99 teams, top public score 0.08 (about 5 of 58), most at 0.03-0.06.
  - **Going over 12 h fails the whole submission**, with no partial score (Nir Aberman, topic 752017). They also found that test-running steps cost more on the hidden repos than local timing suggested.
  - **The hidden repos look Google-style:** swegemma sets `TEST_TMPDIR=/tmp` (absltest/Bazel) and `python_classes = Test* *Test`, and the sandbox runs Python 3.13 (`data/competition/docker/Dockerfile.sandbox`). Expect colocated `*_test.py` files, not just `tests/`.
  - **One team's write-up** (`rodriguescarson/gemma-swe-agent`, best 0.17): hidden tasks took 1.6-1.8x as long as public ones (their 5 min / 70 call agent, timed from submission to score, so queue and validation time are mixed in), their 74-task local screen didn't rank their hidden scores (two local ties scored 0.17 and 0.10), and the graph tools found the right file far less often than grep-style search (top-1 file recall 0.04).

- **Leaderboard:** the top is about 0.24 and most teams score 0.12-0.18.
  - The public LB counts 58 tasks, and the shown score is truncated (not rounded) to two decimals, so each score maps to one task count: 0.12 = 7, 0.13 = 8, 0.15 = 9, 0.17 = 10, 0.18 = 11, 0.20 = 12, 0.22 = 13, 0.24 = 14.
  - Identical zips differ by up to 6 of 58 tasks (one archive scored 0.12, 0.10 and 0.06). Single scores can't rank close configs.
- **Kaggle returns only a score:** no per-task results or logs for submissions.
- **12B and E4B solve far fewer tasks than 31B with the same files, and are not faster per task** (dmitriigluzdov's notebook and datasets, checked 2026-10-21).
- **12B decodes at about 68 tokens/s on Kaggle,** measured from the trace in the organizers' getting-started notebook output. So 4 min is about 16k output tokens. 31B decodes about 34 tokens/s on 4x L4 (our k1 traces).
- **The public 31B recipes:** Budget-Fit (`verracodeguacas/gemma-4-agent-budget-fit-single-agent`, 0.18, 8-11 of 58 over 7 runs) and `honghanhhh/gemma-4-baseline-lb-0-24` (0.24).
  - Both use one agent with no sub-agent: thinking 4096, `max_output_tokens` 8192, temperature 0.2.
  - Budgets: 8 min, 28 tool calls, 240 s command timeout.
  - Their prompts carry a call plan (edit by call 12, no new exploration after call 20) and ban the graph tools.
  - The call cap and plan keep tasks short enough to finish in 12 h. A 12 min cap without them ran past 12 h ("Notebook Exceeded Allowed Compute").
- **The forum's `search_similar_code` overflow** (100k+ chars, crashing the task) is fixed in swegemma 0.2.11: results are capped at 5,000 chars.
- **Read the forum from the CLI:** `kaggle competitions topics list gemma-4-developer-agent`, then `kaggle competitions topics show gemma-4-developer-agent <id>`.
- **Kaggle-side failures happen in waves** (queue timeouts on 2026-10-08, vLLM startup timeouts on 2026-10-21). Hosts have rerun or rescored affected submissions before; check the forum before assuming the zip is broken.
- **Queue waits have been 14-33 h,** with 1 pending submission allowed, so plan submissions days ahead of deadlines.
- **The public training tasks are mostly unsolvable in the stock local harness.**
  - Only 43 of 129 pass even with the gold patch (we reproduced this; our fix gets 106, see "Local evaluation").
  - The community notebook `busyaprime/119-of-129-sound-the-gemma-4-grader-rebuilt` gets 119 by installing test deps from PyPI.
  - The hosts say the hidden test set validates 100%.
- **A submission using an ADK skill reportedly scored 0.00.**
- **`ParallelAgent` with tools is broken** in ADK 1.36.
- **Trajectories from other models may be used for training "in accordance with their model license terms"** (Kaggle staff, topic 742807, 2026-09-29; found 2026-11-11). Whether sending competition data to an outside host is allowed (rule 2.4.b) is still unanswered.
- **LoRA on 31B (forum, checked 2026-10-24; topics 749191, 744331, 750713, 751596):**
  - **It starts and scores on the scorer:** the hosts have seen LoRA submissions up to rank 64 score. It needs `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1`, which the scorer and the getting-started notebook (and our kernel) set; without it, any adapter OOMs at startup.
  - **It costs KV cache:** with `--enable-lora` vLLM captures every CUDA graph twice, so KV drops from about 36k to 27.7k tokens (util 0.80). Prompts up to 28k tokens still complete. A submission can't pass `cudagraph_specialize_lora: false` to avoid it.
  - **It is still flaky:** one team's rank-16 bundle scored once and failed at startup once; another team's rank-16 bundle ran past 12 h while the same files without it scored 0.15.
  - **It costs time:** decoding is about 11-30% slower (two teams' measurements). At k1's 306 s per task (10.2 h for 120 tasks), 15-20% puts the run at about 12 h, so an adapter needs a shorter per-task budget.
  - **No team has reported a LoRA that beats its prompt-only baseline.** SFT on Qwen3-Coder and DeepSeek trajectories (up to 2,000 runs) and on Gemma's own solved runs all tied or lost on paired evals; one adapter scored 0.12 against that team's prompt-only 0.15-0.17. Another adapter's lora_alpha/r of 2.0 made it loop until it scored 0; 1.0 fixed that. That team's training data had no thinking traces while inference ran with thinking on, which bloated the thinking.
  - **Train on the unquantized checkpoint:** PEFT can't attach to the `-qat-w4a16-ct` weights.

## Findings from local runs (24-task dev set, 2026-10-19/20)

| Run | Change | Resolved |
|---|---|---|
| `base-starter-e2b` | starter config on E2B | 0/24 |
| `v1-fixes` | `max_output_tokens` 4096, thinking 2048, no `write_file` | 0/24 |
| `v2-unescape` | + JSON-escaping and small-edit rules in `system.md` | 1/24 |
| `v3-gemma-sampling` | + temperature 1.0, top_k 64 | 0/24 |
| `v4-e4b` | v3 config on E4B (15 min local budget, it decodes slower) | 1/24 |
| `v5-prompt` | rewritten `system.md` (Codex + opencode), E4B, 12 min | 3/24 |

- **The v5 prompt rewrite took E4B from 1/24 to 3/24 with less time** (12 min vs 15).
  - New solves: `fastapi_14458` and `requests_7427`. `requests_7315` was solved before too.
  - All 3 fixes are real: they match the gold patch's behaviour on the issue's cases, not just the tests.
  - The agent works longer: 16 tool calls per task vs 11.5. 2 tasks hit the time limit.
  - One run at temperature 1.0, so ±1-2 tasks may be noise.

- **`max_output_tokens: 16384` (the starter's and the documented default) caps the prompt at 16k tokens.** vLLM rejects prompt + max_tokens > 32768, so long tasks crash with ContextWindowExceededError. 9/24 in the baseline; 0 after the fix.
- **`write_file` destroys files:** `read_file` shows at most 150 lines, so whole-file rewrites drop the rest (one run turned a 1,100-line file into 3 lines).
- **E2B loops at temperature 0.2:** 16k-token runs repeating one sentence, half of all output tokens in the baseline. Temperature 1.0 / top_k 64 removed them.
- **E4B is only slightly better:** `edit_file` matches 46% vs 26%, 22/24 non-empty patches vs 15, right file 11/24 vs 10/24, but still 1/24 solved.
- **E2B can't write correct fixes:** after the fixes it edits the right file in about 10/24 tasks but solves almost none, and only ~25% of its `edit_file` calls match. Config tuning has plateaued; the limit is model size.

## Kaggle submissions

| Date (UTC) | Ref | What | Public score |
|---|---|---|---|
| 2026-10-19 | 57408242 | 12B, v3 config (commit a23fc4d) | 0.06 |
| 2026-10-20 | 57436685 | 12B, v5 prompt rewrite (commit 5ed61d0) | 0.06 |
| 2026-10-21 | 57480561 | 31B, one agent, v5 prompt + call plan, 8 min / 28 calls (commit 841f79c) | failed: "Notebook Threw Exception", no score, within ~75 min |
| 2026-10-22 | 57515976 | #3 resubmitted unchanged (same files, commit 841f79c) after no host rerun | failed the same way, within ~25 min |
| 2026-10-23 | 57565241 | 31B, 6 min / 28 calls, prompt with 150-line reads and 2 repro tries (run `k2`, commit 1364fa1) | 0.12 |
| 2026-10-24 | 57604652 | #5 plus the terse-thinking section (run `k7`, commit 46b171d), otherwise unchanged; in our runs Gemma ignored the section, so this is mostly a second sample of #5 | 0.13 |
| 2026-10-25 | 57638775 | #5's files (k2) with an 8 min cap (was 6) and the call plan's header saying "8 minutes"; tests whether the 6 min cap is why we average below Budget-Fit | **0.15** |
| 2026-10-27 | 57700824 | #7's files with the workflow's Reproduce step removed (run `k11`: 17/40 on `eval/kaggle40.txt`, same as k1, fewer empty patches); #7's own files are kept in `build/sub7-submission/` | **0.15** |
| 2026-10-28 | 57745407 | #8's files simplified toward the public recipe (run `k13`, see "Current state"): temperature 0.2, `git grep`, search only `/workspace`, `git ls-files` test discovery, unittest fallback; graph-tools line, Autonomy section, 150-line reads and escape examples dropped. Not run on 31B (smoke test only: 3/3 on E4B) | **0.18** |
| 2026-10-30 | 57801609 | k13 plus one check / one repair then submit, a grading section, a contract step, one `git grep`, reads up to 120 lines and a `get_status` 90 s exit (run `k14`, see "Current state"); temperature 0.2. Not run on 31B | 0.15 |
| 2026-11-01 | 57873100 | k13's prompt at temperature 1.0 with 32 tool calls, 8 min (run `k16`: 17/40 on `eval/kaggle40.txt`, 297 s per task). Two changes from #9, so one score can't attribute the result | **0.18** |
| 2026-11-03 | 57958644 | #9's files unchanged (commit 6c0710d, run `k13`): temperature 0.2, 8 min / 28 calls / 240 s. Second draw of the same config | 0.17 |
| 2026-11-09 | 58174098 | k25: k13 (#9) with the call plan's "after call 20" line replaced by rules keyed on the harness's `budget_warning` (edit within 2 calls if unedited; at 5 or fewer left, one check and submit). No 31B run; output per call should not rise, since the lines only end runs sooner | **0.20** |
| 2026-11-10 | 58213672 | k27: k25 plus two command templates (`grep -A60` function view after `git grep`, 150-line reads; pytest piped to `tail -n 40`). No 31B run; E4B smoke only (templates barely copied there, output per call level with k25) | 0.18 |
| 2026-11-11 | 58236792 | k25's exact files on E4B (`gemma-4-e4b-it-qat-w4a16-ct`), 8 min / 28 calls, temperature 0.2. First small-model draw; local E4B runs of this family solve 5-6/40 public tasks against 31B's 17 | 0.06 |
| 2026-11-12 | 58283198 | k22 on E4B: locator, then a fresh-context fixer (`include_contents: none`), 8 min / 28 calls, temperature 0.2. Local E4B: 11 and 7 of 40 against a 5-6 baseline, time per task level with the baseline | 0.03 |
| 2026-11-13 | 58319302 | #15's exact files again (k25 on 31B, `build/k25-submission/`): 8 min / 28 calls, temperature 0.2. Second draw of our best score; read against the k13 family's 11, 11, 10, 12, 11 | 0.17 |
| 2026-11-15 | 58405289 | #15's exact files a third time (k25 on 31B, `build/k25-submission/`), 8 min / 28 calls, temperature 0.2 | 0.13 |
| 2026-11-17 | 58482231 | k29: k25 plus `git log` in Locate, pytest / `x_test.py` verify, absl line, JSON-escape and heredoc lines, issue pinned (`build/k29-submission/`). No 31B run | 0.12 |
| 2026-11-19 | 58560454 | k32: k25 with `edit_file` removed; every edit through one quoted-heredoc `run_command` that asserts the old text is unique and prints `git diff` (`build/k32-submission/`). 13-task run only (`k32h`: 6/13, 336 s) | 0.12 |
| 2026-11-21 | 58665865 | k33: k25's exact files plus a "Lines with backslashes" section (view with `sed ... \| sed 's/\\/＼/g'`, edit with a decoding heredoc that asserts the old text is unique and prints `git diff`); `edit_file` kept, no JSON-escape line (`build/k33-submission/`). No 31B run | 0.15 |
| 2026-11-22 | 58747193 | k34-skills: k25 plus a `repo-scout` skill that installs a `pc` CLI (locate, show function with callers/tests/history, tests, test, run) used through `run_command`; 29 calls (`build/k34-skills-submission/`). E4B smoke only | 0.08 |
| 2026-11-24 | 58841182 | k35-combo2: k25 plus the issue pin, the backslash section, a `*_test.py` / `python3 x_test.py` Verify line, absl and stub lines, `git log` and tree-gap Locate lines, the quoted-heredoc line (`build/k35-combo2-submission/`). 40-task run `k35c2`: 18/40, 289 s | 0.15 |
| 2026-11-26 | 58953668 | k25's exact files a fourth time (`build/k25-submission/`), 8 min / 28 calls, temperature 0.2: drift control after five derivative draws of 5-9 | **0.18** |
| 2026-11-28 | 59052254 | k25's exact files a fifth time (`build/k25-submission/`): another draw for the final pick | 0.17 |
| 2026-11-30 | 59143527 | k25's exact files a sixth time (`build/k25-submission/`): another draw for the final pick | 0.17 |
| 2026-11-08 | 58105529 | k22: locator, then a fresh-context fixer (`include_contents: none`) running k13's prompt; 8 min / 28 calls / 240 s, sampling as k13 (see the fourteenth round in "Results"). Only an E4B smoke test (3/3), no 31B run | failed: "exceeded the allowed runtime" (over 12 h), no score |
| 2026-11-06 | 58062893 | #9's files plus `include_thoughts: false` (run `k19`): earlier thoughts are stripped from the history. Not run on 31B; a 3-task E4B smoke test ran end to end (2/3) and showed the prompt growing about half as fast | failed: "exceeded the allowed runtime" (over 12 h), no score |

- **#5 is our first 31B score: 0.12, double the 12B submissions.** It finished inside 12 h, so 6 min / 28 calls fits the scorer.
  - 0.12 is about 7 of 58 public-LB tasks: level with the plain 31B starter (~0.12) and just under the median (0.13).
  - The same files solved 10/24 (42%) of our public dev tasks, so the hidden private-repo tasks are about 3x harder than the public ones.
  - The public 0.18 config scores 8-11 of 58 over 7 runs, so one 0.12 can't tell us whether k2 is worse than it or just unlucky.
- **#6 scored 0.13, our best so far: one task more than #5** (8 of 58 against 7; the board truncates, so 0.01 here is exactly one task).
  - Gemma ignored the terse-thinking section in our runs (k7), so #5 and #6 are close to two samples of the same agent. One task is well inside the noise (identical zips differ by up to 6 of 58).
  - Read the pair as: k2's files score about 0.12-0.13 on the public LB, level with the median (0.13) and below the public 0.18 config's 8-11 of 58.
  - It also finished inside 12 h, the second 6 min / 28 call run to do so.
- **#7 scored 0.15, our best: 9 of 58,** one more than #6 and two more than #5. The only change from #5 is the cap (6 min to 8, plus the call plan's header).
  - **Read it as solving more, not just losing less time.** The hidden tasks are about 3x harder than the public ones, and harder tasks are still searching or editing at minute 6. At 6 min, 36 of 140 of our Kaggle task runs hit the clock, 21 of them with no edit yet. The extra 2 minutes let more of them land a fix.
  - One team measured hidden tasks at 1.6-1.8x the public time (see "Added 2026-10-24"), which is one reason the cap binds there. It can't hold for every task, though: at 1.6x, 8 min / 28 call configs would take about 15 h, and they keep finishing inside 12 h.
  - Still one draw. 9 against #5/#6's mean of 7.5 is z about 0.8; the 2026-10-27 research puts the cap's effect at about +1 task (P about 0.85 that it helps). Our three draws (7, 8, 9) average 8.0, against Budget-Fit's 10.0.
  - It finished inside 12 h, the first of our 8 min runs to score. Kaggle doesn't report how long scoring took: there is no runtime field in the API, and the Submissions page doesn't show one either (checked 2026-10-27).
- **#8 scored 0.15 too: 9 of 58, the same as #7.**
  - **Read it as a second draw of #7's agent.** k11 showed Gemma reproducing just as much without the instruction (28% of agent time), so removing the step changed the prompt more than the behaviour. It says nothing about whether reproducing hurts.
  - **8 min draws: 9, 9 (mean 9.0); 6 min draws: 7, 8 (mean 7.5).** The 1.5-task gap is z about 1.0 (SD about 1.56 per draw); it points at the cap but doesn't prove it.
  - **Gap to Budget-Fit's mean of 10.0 is now 1 task** (z about 0.8): inside the noise.
  - It finished inside 12 h, our second 8 min run to score.
- **#9 scored 0.18: 11 of 58, our best by 2 tasks.** It is k13: #8's files simplified toward the public recipe (see "Current state").
  - **Many changes at once** (temperature 0.2, `git grep`, the `/workspace` rule, `git ls-files` test discovery, the unittest fallback, four prompt blocks dropped), so one score can't say which one did it.
  - **Still one draw.** 11 against our two temperature-1.0 draws at 8 min (9, 9) is z about 1.1-1.5. Budget-Fit drew 11 in 4 of its 10 draws (mean 10.0), so 11 also fits a mean-10 config on an ordinary day. A second draw of the same zip decides.
  - **What moved our score so far was structure, not advice:** the budget (6 min to 8) and now sampling, search commands and fewer rules. Lines asking Gemma to behave differently (terse thinking, no reproducing) changed nothing in our runs.
  - It finished inside 12 h.
- **#10 scored 0.15: 9 of 58,** two below #9. It is k14: k13 plus the verify-and-submit rules, still at temperature 0.2.
  - **Our 8 min draws are now 9, 9, 11, 9** (mean 9.5). The 11 was the outlier, so read #9 as partly luck, or k14's rules as a small loss. One draw can't tell those apart.
  - On public tasks k14's prompt (run `k15`, at 1.0) solved the same 17/40 as k11 and checked less, so the rules didn't break anything visible.
  - It finished inside 12 h.
- **#11 scored 0.18: 11 of 58, level with #9, our best.** It is k16: k13's prompt at temperature 1.0 with 32 calls (#9: 0.2, 28 calls).
  - **Read the two as one result, not two routes: k13's prompt drew 11 twice.** Our other 8 min prompts drew 9, 9, 9. The 2-task gap is z about 1.4 (SD about 1.56 per draw): suggestive, not proven.
  - **Temperature and 4 more calls show no effect in either direction.** One draw each, and both changed at once, so this can't separate them.
  - **Our 8 min draws are now 9, 9, 11, 9, 11** (mean 9.8), level with Budget-Fit's 10.0.
  - It finished inside 12 h, with k16's slower pace (297 s per task on public tasks, against 272-283 s).
- **#12's plan: a second draw of #9's exact files.** 10 or more supports k13's prompt as better than our earlier ones; 9 or less means the two 11s were partly luck. Chosen over k16 because it is about 25 s per task faster on public tasks for the same score.
- **#12 scored 0.17: 10 of 58,** one below #9 with the same files, which is inside the noise.
  - **k13's prompt has now drawn 11, 11, 10** (mean 10.7; the 11s are #9 and #11, and #11 ran temperature 1.0 and 32 calls). Our other 8 min prompts drew 9, 9, 9. The 1.7-task gap is z about 1.3 (SD about 1.56 per draw): it leans toward k13 but doesn't prove it.
  - **By #12's own test (10 or more) k13 holds up, but it is level with the public recipe:** Budget-Fit's mean is 10.0 (z about 0.65).
  - **Our 8 min draws are now 9, 9, 11, 9, 11, 10** (mean 9.8).
  - It finished inside 12 h.
- **#13's plan: k13 with `include_thoughts: false`, nothing else.**
  - Thoughts were about 80% of output tokens and were resent on every call, filling the context toward compaction; compaction before the first edit solved 17/81 against 51/79 (confounded).
  - Read against k13's 11, 11, 10: 12 or more points to a gain, 9 or less to harm (Gemma's docs want thoughts kept between tool calls), 10-11 to no visible effect.
  - E4B smoke test (`e4b/results/e4b-k19-smoke`, 3 tasks): in `rich_3905` 6,521 output tokens grew the prompt by 3,558, against 3,398 and 6,180 with thoughts on (`e4b-k13-smoke`).
- **#13 ran past 12 h: `include_thoughts: false` makes Gemma think more per call.**
  - Error: "Your submission notebook exceeded the allowed runtime". No forum reports of a runtime wave on 11-06/07, and k13's identical files finished inside 12 h three times, so the change is the cause.
  - The E4B smoke test already showed it and was misread: output per model call rose from 275 to 521 tokens (calls over 1,000 tokens: 2 of 37 against 5 of 25). Without its earlier thoughts the model re-derives its reasoning on every call, so each call takes about twice as long, and the time saved on history is far smaller (prompt length costs almost nothing thanks to the prefix cache).
  - On 31B at about 28 ms per output token, that pushes most tasks toward the 8 min cap, and 120 tasks at 8 min is 16 h.
  - **Lesson: any change that can move output per call needs a 31B notebook run for timing before it is submitted.** Check output tokens per model call in local smoke runs, not just whether they finish.
- **#14's plan: k22, submitted without a 31B timing run, by the maintainer's choice (2026-11-08), to test the fresh-context fixer on the hidden tasks directly.**
  - Risk: k21 (same structure, shared history) took 320 s per task on public tasks, about 10.7 h for 120, and k22 wrote 56% more output than k13 in the E4B smoke test. Running past 12 h, as #13 did, is possible.
  - Read against k13's 11, 11, 10: 12 or more points to a gain worth more draws; 9 or less to harm; a failure on runtime means the structure needs a shorter budget before another try.
- **#14 ran past 12 h too, the second runtime failure in a row** (same error as #13: "Your submission notebook exceeded the allowed runtime").
  - Both failures changed how much the model writes per task: #13 roughly doubled output per call, and k22 added a second agent's report plus 56% more output in the E4B smoke test. k13's own files finished inside 12 h three times.
  - k21 (the same two-agent structure) already sat at about 10.7 h for 120 public tasks. Hidden tasks run longer than public ones, so a config near 10.5 h on public tasks has no margin.
  - **Rule from here: no submission without a 31B notebook run, and its Phase 1 time per task must be at most about 285 s** (k13-like configs at 272-283 s have always finished; 297 s finished once with k16).
- **#15's plan: k25, the first rule keyed on text the harness renders.** Read against k13's 11, 11, 10: 12 or more points to a gain worth more draws (then try C3, 20 calls so the warning fires at call 10); 9 or less to harm; a runtime failure would be a surprise, since the lines can only shorten runs.
- **#15 scored 0.20: 12 of 58, our best by one task.** It is k25: k13 plus the two `budget_warning` lines.
  - **Still one draw.** 12 against k13's 11, 11, 10 (mean 10.7) is z about 0.8 (SD about 1.56 per draw): it points toward a gain but doesn't prove it. By #15's own test (12 or more) it earns more draws.
  - **Our 8 min draws are now 9, 9, 11, 9, 11, 10, 12** (mean 10.1).
  - It finished inside 12 h, the first submission to finish since #12.
- **#16's plan: k27, a gamble on command templates.** 31B copied the `git grep` example in 57-78% of tasks, so the bet is that it copies `grep -A60` too and saves about 1 call per task. Read against the k13 family's 11, 11, 10, 12: 13 or more earns more draws; 9 or less points to harm; a runtime failure would mean the bigger command outputs slowed the run, and k25 goes back in.
- **#16 scored 0.18: 11 of 58,** one below #15. It is k27: k25 plus two command templates.
  - **Read it as another draw of k13's agent, not as harm.** The k13 family has now drawn 11, 11, 10, 12, 11 (mean 11.0); 11 sits on the mean, and one task below #15 is z about 0.6.
  - **The templates likely never fired:** in k28's 31B run (same templates, 13 hard tasks) `grep -A` appeared in 2 of 13 tasks, 0 of 2 test runs piped to `tail`, and the median `read_file` span was 21 lines. So #16 tested almost nothing.
  - **#15's 12 was likely the lucky draw:** k26 showed 31B ignoring both `budget_warning` lines.
  - It finished inside 12 h.
- **#17's plan: where do we stand with E4B?** The small-model bonus ($10,000, best private score among final picks on E2B/E4B) has 861 teams, top 0.12 (7 tasks, one draw), 18 teams at 0.10. Free compute can't pay for a 31B LoRA with iterations (28-35 quota hours a shot; T4s can't hold 31B), but E4B trains on the local 5060 (bf16; T4s lack bf16) and evaluates on the local 5060 with no quota. Guess for this draw: about 4 of 58. At 4-5 or more, the next project is an E4B LoRA aimed at its `edit_file` misses (about 4 in 10 edits fail on copied escapes). A small-model entry must be one of the two final picks.
  - **Corrected 2026-11-12:** the target is wrong: E4B's main failure is editing the wrong file (see "Added 2026-11-12"). Try the locator-then-fixer tree locally first; a LoRA, trained on Kaggle's TPU quota, only if that doesn't fix it.
- **#17 scored 0.06: 4 of 58,** the guess. It is k25's files on E4B, with nothing tuned for the small model.
  - **Hidden tasks halve E4B's rate, as they do 31B's:** 5-6 of 40 public (about 14%) against 4 of 58 (7%); 31B goes from 17 of 40 (42%) to 11 of 58 (19%).
  - **Small-model board** (hosts' notebook, run of 2026-11-10 23:55 UTC, before our score; 861 teams): 0.12 (1), 0.10 (18), 0.08 (84), 0.06 (239), 0.05 (240), 0.03 (181), 0.01 (67), 0.00 (31). 0.06 ties for ranks 104-342; the median is 0.05 (3 tasks).
  - **One draw:** at a true mean of 4 the SD is about 1.9 tasks, so this fits a mean of 2-6. The leaders' 6-7 are the best of many draws, so their true means are likely lower than shown.
  - It finished inside 12 h (submitted 12:00 UTC, scored before 20:45 UTC the same day: under 9 h including the queue).
- **#18's plan: k22 on E4B, the first small-model challenger.** Chosen over a sixth 31B draw of the k13 family (no new information, and no GPU quota to time a new 31B config). Read against #17's 4 of 58: 6 or more (0.10) supports the local gain and earns more draws; 3-5 is inside one draw's noise (SD about 1.9); a runtime failure would mean the tree costs more time on hidden tasks than locally (188-202 s per task against 183-203 s), though #17 finished in under 9 h. A small-model entry only counts for the bonus as one of the two final picks.
- **#18 scored 0.03: 2 of 58,** two below #17 (k25 on E4B, 4 of 58). It finished inside 12 h.
  - **The local gain did not carry over.** Locally k22 averaged 9.0 of 40 against the baseline's 5.5; on the hidden tasks it drew 2 against 4. By #18's own test (6 or more) it fails, and 2 sits below the 3-5 noise band.
  - **Not proof of harm either:** one draw each, SD about 1.9 per draw, so the 2-task gap is z about 0.75.
  - **A guess at why (unchecked):** the public tasks are fastapi and rich, repos the model has likely seen, so a read-only locator can point at the right file from memory; on private repos it has nothing to recall, and the fixer, which sees only the report, inherits any wrong pointer with no way back to the issue.
  - **Lesson: on E4B, as on 31B, local public-task gains don't rank hidden-task scores.** k22 is dropped as the small-model pick; the E4B entry stays k25's files (#17).
- **#7's plan, as submitted:** k2's files, only 6 min changed to 8 (and the prompt's call plan header to match).
  - #5 and #6 average 7.5 of 58 against Budget-Fit's 10.0 over 10 draws; the 6 min cap is the main suspect (see "Added 2026-10-25").
  - One draw can't settle it (SD about 1.5 tasks): 10 or more would point at the cap, 8 or less would point at the prompt (the reproduce step). Plan 2-3 draws before choosing.
  - 12 h risk: Budget-Fit's 8 min / 28 call files scored at least 10 times inside 12 h, and #3/#4 failed on the scorer's side, not on time.
  - **What the traces say about the cap** (k1, k2, k3, k7, k10 on Kaggle, 140 task runs): 40 hit 6 min; 15 of those resolved anyway (the edit was already in), and 14 of the 25 that didn't had an edit and were testing or reproducing when cut. Those are what 8 min can win.
  - **On public tasks, the 8 min config's extra time won nothing visible:** in `lb024`, 10 of 25 tasks ran past 6 min and 2 resolved, both tasks that 6 min runs also solve. So any gain has to come from the hidden tasks, which are harder and take longer to crack.
  - **They can't be 1.6-1.8x slower across the board:** scaling our traces by 1.6-1.8 puts an 8 min config at 14-16 h for 116 tasks, yet such configs keep finishing inside 12 h. k2's time profile matches `lb024`'s (both about 320 s per task modelled at x1.0), so #7 should fit as they do.
- **The prompt rewrite did not move the Kaggle score on 12B** (0.06 both times), though it took local E4B from 1/24 to 3/24. 0.06 is about 3-4 of ~60 public tasks, inside the ±0.04 rescoring noise.
- **#3 most likely failed on Kaggle's side, not ours.**
  - Many teams reported "Notebook Threw Exception" on 2026-10-21, on configs that ran the day before (forum topics 751264, 751339).
  - One cause seen that day: `ServerStartupError: Inference server did not become healthy within 1200s`, which is uncaught and ends the run before any task.
  - Our zip compiles and ran end-to-end locally on E4B (smoke test, 1/1 solved). We can't see the scorer's log; only the hosts can.
- **#4 failed the same way. Two suspects; the notebook evidence favours the first.**
  - **Slow 31B weight loading on Kaggle.** Our own 4x L4 notebook (`pit-crew-eval-k1` v1, 2026-10-22) hit the same `ServerStartupError`: vLLM sat at "Loading safetensors checkpoint shards: 0/1" for 18 min reading the 31B weights from `/kaggle/input`, then the 1,200 s limit ended the run. #3 and #4 both failed within ~25 min, which matches. One team measured startup at 514-1,677 s on 2026-10-21, with 3 of 7 starts over the limit.
  - **The 8 min cap.** Every zip reported with 8 min / 28 calls has failed since 2026-10-21 (ours twice, fy.wang twice, 大师在流浪 once; forum topic 743683), and the same two teams' 6 min versions scored. But zips with 5 min caps failed too, and other teams' 31B zips scored the same day.
  - A submission can't change how fast the scorer loads weights. The next submission uses 6 min anyway (28 calls, the rest unchanged), which removes the second suspect.
- **The hosts confirmed the failures were on their side** (Ryan Holbrook, forum topic 751339, 2026-10-22 13:45 UTC) and said they will rerun affected submissions. Our IDs are posted in topic 743683. A known-good zip from another team still scored 0.00 on 2026-10-23, so the scorer may still be unreliable.
- **For scale (public LB, 2026-10-20):** 3,296 teams, median 0.13, top 0.24. 0.06 ranks about 2,665th.
- **The plain 31B starter scores about 0.12** (reported by the public `jwj1342/gemma-agent-lab` repo), and it fits the 12 h limit with the starter's 1 min / 10 calls. So 31B is not too slow, and 12B looks clearly weaker.

## Decisions so far

- **Kaggle submissions used 12B first** (`gemma-4-12b-it-qat-w4a16-ct`), on the guess that 31B would be too slow. It scored 0.06, below the 31B starter's ~0.12, so 31B is the next candidate.
- **Switched to 31B on 2026-10-21** after both 12B submissions scored 0.06 and the community found 12B solves far fewer tasks than 31B. Budgets and sampling follow the public 0.18/0.24 configs.
- **12B doesn't fit on the 8 GB local GPU** (10.3 GB download). Local iteration uses E2B/E4B with `run_eval.py --submission <copy>`, so local numbers only track relative changes.
- **LoRA plans are on hold:** a LoRA is tied to its base model, and training one for 12B needs a bigger GPU than this machine.
- **2026-10-27: we submit only our own configs.** Other teams' files (e.g. Budget-Fit's) are a source of ideas, never submitted unchanged, not even as a baseline draw. Ideas they share (no forced reproduce step, `git grep`, a `unittest` fallback) go into our own files one change at a time.
- **2026-10-24: no LoRA for now.** The forum (see "Known issues") shows that LoRA on 31B starts and scores, but it costs 11-30% of decode speed, which the 12 h limit can't absorb at our budget. No team has made one beat its prompt-only baseline. A zero-adapter speed test on Kaggle (`kaggle_push.py --dummy-lora-rank`) was built but cancelled before it ran, since the forum already answers it.

## Rules for agents working here

- **Never commit** `data/`, `.venv/`, `submission.zip`, model weights, or the competition zip. `.gitignore` covers them; don't force-add.
- **Never submit to Kaggle or call a Kaggle API that spends a submission** without the maintainer's explicit go-ahead. Submissions are capped at one a day.
- **Keep `submission/` declarative:** YAML, Markdown, and adapter files only. Validate before zipping.
- **Stopping vLLM:** kill by PID, or use a pattern that can't match your own shell, e.g. `pkill -f "[.]venv/bin/vllm"`.
  - A plain `pkill -f "vllm serve"` matches the shell running the command and kills it.
  - The same goes for `pgrep -f` in a wait loop (`while pgrep -f "run_eval.py --name x"`): it matches its own shell and never ends. Use `[r]un_eval.py`.
- **Long local jobs must run as their own systemd unit,** e.g. `systemd-run --user --unit=<name> --collect --working-directory="$PWD" bash build/<script>.sh`. `setsid nohup` is not enough: the agent session runs in a systemd scope, and when that scope stops (session closed or restarted) every process started from it is killed, vLLM included. This ended the first E4B locator-pairs batch after 32 minutes on 2026-11-12.
- **GPU memory is tight (8 GB).** Check `nvidia-smi` before starting a second model process.
- **Large files:** don't read `data/competition/tasks.jsonl` or the graphs wholesale. Sample them with `head`, `jq`, or Python.
- **Update this file and `README.md`** when you add scripts, change the setup, or make a decision worth remembering.
