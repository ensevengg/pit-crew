# pit-crew

An autonomous coding agent built on **Gemma 4** for Google's Kaggle competition
**[The Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent)**
(October to December 2026). The agent gets a Python repository and a GitHub-style issue, then
explores the code, edits it and submits a patch. Hidden pytest tests grade the patch, as in
SWE-bench.

| | |
|---|---|
| **Public leaderboard** | best **0.20** (12 of 58 hidden tasks), **rank 587 of 7,238 teams (top 8%)** |
| **Private leaderboard (final)** | **0.15**, in the tied band at ranks ~1,285-2,200 of 7,238 |
| **Submissions** | 28 over 6 weeks (one a day): 12B, 31B and E4B models |
| **Experiments** | about 30 controlled runs of Gemma 4 31B on Kaggle's 4x L4 GPUs, plus dozens of local runs on smaller Gemma 4 models |
| **Hardware budget** | free tiers only: Kaggle's weekly GPU/TPU quota and one 8 GB RTX 5060 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/scores-dark.png">
  <img alt="Public and private score for each of the 28 submissions" src="docs/img/scores-light.png">
</picture>

Data: [`docs/data/submissions.csv`](docs/data/submissions.csv). Chart:
[`scripts/plot_scores.py`](scripts/plot_scores.py). Where the two scores are equal, the
private dot covers the public one.

## How it works

Competitors don't submit code. They submit a declarative bundle: YAML agent configs, prompts,
sampling settings and optional LoRA adapters. The organisers' harness (`swegemma`, built on Google
ADK and vLLM) compiles the bundle and runs it on about 120 hidden tasks from private repos, one
after another, under a hard 12-hour limit for the whole run.

```mermaid
flowchart LR
    I[Issue + repo snapshot] --> A
    subgraph Harness["Scoring harness (Google ADK + vLLM, 4x L4)"]
        A["Gemma 4 31B agent<br/>prompt + sampling from submission/"] -->|tool calls| T["run_command · read_file · edit_file"]
        T -->|results| A
        A -->|submit_patch| D[git diff]
    end
    D --> G[Hidden pytest tests]
    G --> S[pass / fail per task]
```

The final agent ([`submission/`](submission/), config "k25") is a single Gemma 4 31B agent:
- **Budget:** 8 minutes and 28 tool calls per task, temperature 0.2, a 4,096-token thinking budget.
- **Prompt:** a short workflow (locate, edit, verify, submit).
- **Call plan:** rules keyed to the harness's own "N tool calls remaining" warning.
- **Search:** command templates the model reliably copies, such as `git grep -n ... | head -20`.

## What I built

- **A local copy of the scoring setup.** The stock harness can grade only 43 of the 129 public
  tasks, even with the reference fix applied. I fixed version pins, missing test wheels and a
  wheel that shadowed the repo under test ([`scripts/local_grader.py`](scripts/local_grader.py)).
  That took it to 104 of 129 gradeable tasks, run in the same Docker sandbox as the scorer.
- **A vLLM plugin for 8 GB GPUs** ([`tools/vllm_ple_offload/`](tools/vllm_ple_offload/)).
  Gemma 4's small models carry a 4.4 GiB per-layer-embedding table that overflows an 8 GB card.
  The plugin keeps that table in CPU RAM with identical outputs, so the models serve locally at
  the full 32k context.
- **An evaluation pipeline for the 31B model on Kaggle GPUs**
  ([`scripts/kaggle_push.py`](scripts/kaggle_push.py)). It runs the submission on 4x L4 in a
  private notebook, with the scorer's exact vLLM flags, then grades the patches locally in
  Docker. A parallel pre-read of the 23 GB of weights fixed vLLM timing out at startup.
- **Live dashboards** ([`scripts/dashboard.py`](scripts/dashboard.py),
  [`scripts/kaggle_live.py`](scripts/kaggle_live.py)). They show the running task's transcript,
  per-task outcomes and failure counts, streamed from the Kaggle notebook as it runs.
- **Trace analytics:**
  - failure anatomy over 560+ agent runs;
  - pacing statistics ([`scripts/pacing_stats.py`](scripts/pacing_stats.py)) and leak counts
    ([`scripts/leak_stats.py`](scripts/leak_stats.py));
  - a replay tool that re-applies every edit and grades each intermediate tree
    ([`scripts/replay_edits.py`](scripts/replay_edits.py)).
- **A LoRA fine-tuning pipeline** ([`e4b/`](e4b/)):
  - QLoRA on Gemma 4 E4B, fitted onto the 8 GB GPU;
  - synthetic training episodes built from 5,400 SWE-rebench tasks, rendered token for token
    through the scorer's own chat template;
  - a teacher-model labelling run on Kaggle;
  - rejection sampling (training on the model's own winning attempts).

## What I learned

1. **Leaderboard noise is bigger than most of the improvements.** Byte-identical submissions
   vary by about ±1.5 tasks (SD) per draw, measured over 53 identical-file draws across teams.
   My final config (k25) drew 12, 10, 8, 11, 10, 10 of 58 on the public board. Over my 20
   scored 31B submissions, the public and private scores were uncorrelated (r = -0.16). In the
   end I picked finals by mean score over repeated draws, not by best single score.
2. **The model copies command examples and ignores prose.** When the prompt's search example
   changed from `grep -rn` to `git grep -n ... | head -20`, `git grep` went from 0% of tasks
   to 57-78%. Instructions about *how* to think (terse reasoning, "edit by call 12", "don't
   reproduce first") changed nothing measurable.
3. **The first fix attempt decides the task.** 162 runs were hand-judged against the reference
   fix. When the first edit matched the reference, 50 of 53 runs solved the task; any other
   first edit solved 2 of 73. A later partial edit never added the missing places.
4. **Gains on public tasks don't carry over to private repos.** On Gemma 4 E4B, a
   locator-then-fixer agent tree averaged 9 of 40 public tasks locally against a baseline of 5.5, then scored lower than
   the baseline on the hidden set. The public tasks come from popular repos (FastAPI, Rich) that
   the model has likely seen; the hidden ones don't.
5. **Fine-tuning on a teacher's explanations erased the model's own reasoning.** Training on
   notes written by a teacher that knew the answer cut the model's reasoning from about 4,700
   characters to 350 per step. First-edit accuracy fell from 8% to 6%. Rejection sampling on the
   model's own winning attempts kept its reasoning, but accuracy stayed level with the base model.
6. **Time limits are a design constraint, not a footnote.** Two submissions failed by running
   past 12 hours. Each one changed how many tokens the model writes per call. After that, every
   candidate got a timing run on the real GPUs before it was submitted.

The full lab notebook is [AGENTS.md](AGENTS.md): every run, its numbers and the decisions made
from it. Longer write-ups are in [`docs/`](docs/) and [`reports/`](reports/).

## Repo map

| Path | What it is |
|---|---|
| [`submission/`](submission/) | The final agent bundle (config k25): `agent.yaml`, prompt, sampling, budgets |
| [`scripts/`](scripts/) | Local serving, evaluation, grading, Kaggle runs, dashboards and trace analysis |
| [`tools/vllm_ple_offload/`](tools/vllm_ple_offload/) | vLLM plugin that fits Gemma 4 E-models on 8 GB GPUs |
| [`e4b/`](e4b/) | Fine-tuning code for Gemma 4 E4B (data pipeline, QLoRA trainer, evaluation) |
| [`eval/`](eval/) | Task lists: the 104 gradeable public tasks and the dev subsets |
| [`env/`](env/) | Builds the Python environment from the competition's wheelhouse |
| [`docs/`](docs/), [`reports/`](reports/) | Research write-ups, the score data and the chart |
| [`AGENTS.md`](AGENTS.md) | The lab notebook and the guide for AI coding agents working here |

## Quick start

Needs Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), Docker, and the Kaggle CLI logged
in to an account that has joined the competition.

```bash
kaggle competitions download -c gemma-4-developer-agent -p stuff-from-kaggle
unzip stuff-from-kaggle/gemma-4-developer-agent.zip -d data/competition
kaggle datasets download metric/gemma-4-developer-agent-wheelhouse -p data/wheelhouse --unzip
kaggle models instances versions download google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2 \
  -p data/models/gemma-4-e4b-it-qat-w4a16-ct --untar

./env/setup_venv.sh                                         # builds .venv
./scripts/serve_local.sh gemma-4-e4b-it-qat-w4a16-ct        # http://127.0.0.1:8000/v1

./scripts/build_sandbox.sh && ./scripts/build_test_wheels.sh
.venv/bin/python scripts/run_eval.py --name first-run --tasks-file eval/dev.txt \
  --model gemma-4-e4b-it-qat-w4a16-ct
.venv/bin/python scripts/summarize.py results/first-run
.venv/bin/python scripts/dashboard.py first-run              # live view at http://127.0.0.1:8765
```

Competition data, model weights and run outputs are not in the repo: they come from Kaggle under
the competition's terms.

## License

MIT, see [LICENSE](LICENSE).
