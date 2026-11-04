# pit-crew

An entry for the Kaggle competition **[Google - The Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent)**: build a Gemma 4 coding agent that fixes real bugs in Python repos.

## The competition in 30 seconds

- **The task:** the agent gets a repo and an issue, edits the code, and submits a git diff.
- **The score:** the percentage of about 120 hidden tasks whose diff makes the hidden tests pass.
- **What we submit:** a zip of YAML agent configs, prompts, and optional LoRA adapters. No Python code.
- **The models:** one Gemma 4 model per submission (31B, 12B, E4B or E2B), 4-bit quantized, with a 32k context.
- **Run limits:** 12 hours for the whole run, 1 submission per day.
- **Deadlines:** entries close 2026-11-25; final submission is 2026-12-02 (23:59 UTC).

## Status

| Area | State |
|---|---|
| Competition data, wheelhouse, E2B model | Downloaded (local, not in git) |
| Python environment (`.venv`) | Working: swegemma, ADK, vLLM 0.19.1 |
| Model served locally on an 8 GB GPU | Working: E2B at the full 32k context, about 40 tok/s |
| Local evaluation (Docker sandbox and grader) | Working: 104 of 129 public tasks gradeable, 24-task dev set |
| Agent config in `submission/` | 31B, one agent, 8 min / 28 calls, rewritten prompt with a call plan and reading rules (see AGENTS.md) |
| Local dev-set score | E2B 0-1 of 24; E4B 1 of 24, 3 of 24 with the rewritten prompt; 31B (Kaggle notebook) 10 of 24, 17 of 40 public tasks |
| LoRA training | On hold (12B needs a bigger GPU) |
| Kaggle submissions | #1 (12B, v3 config): public 0.06 (median team 0.13); #2 (12B, v5 prompt): 0.06; #3 (31B, public-config budgets) and #4 (same zip): failed on Kaggle's side, hosts promised reruns; #5 (31B, 6 min cap, k2 prompt): **0.12**; #6 (k2 + terse-thinking lines, run k7): **0.13** (one task more; noise); #7 (k2 at 8 min): **0.15** (9 of 58); #8 (#7 without the reproduce step, run k11): **0.15** again; #9 (k13: simplified toward the public recipe, temperature 0.2): **0.18**, our best (11 of 58); #10 (k14: k13 plus one check / one repair then submit): 0.15; #11 (k16: k13's prompt at temperature 1.0 with 32 calls): **0.18**, level with #9; #12 (#9's files again, second draw): 0.17 (10 of 58) |

## Quick start

Needs: Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), and the Kaggle CLI logged in to an account that has joined the competition.

```bash
kaggle competitions download -c gemma-4-developer-agent -p stuff-from-kaggle
unzip stuff-from-kaggle/gemma-4-developer-agent.zip -d data/competition
kaggle datasets download metric/gemma-4-developer-agent-wheelhouse -p data/wheelhouse --unzip
kaggle models instances versions download google/gemma-4/other/gemma-4-e2b-it-qat-w4a16-ct/2 \
  -p data/models/gemma-4-e2b-it-qat-w4a16-ct --untar

./env/setup_venv.sh        # builds .venv
./scripts/serve_local.sh   # serves E2B at http://127.0.0.1:8000/v1

# local scoreboard (needs Docker)
./scripts/build_sandbox.sh && ./scripts/build_test_wheels.sh
.venv/bin/python scripts/run_eval.py --name first-run --tasks-file eval/dev.txt
.venv/bin/python scripts/summarize.py results/first-run
.venv/bin/python scripts/status.py      # progress of all runs
.venv/bin/python scripts/dashboard.py <run> <run>   # live view at http://127.0.0.1:8765
```

## Repo map

- `submission/`: the agent we submit (`agent.yaml`, prompts, sub-agents, sampling config).
- `env/`: venv build script plus the version pins that make the competition wheels install together.
- `scripts/serve_local.sh`: runs a competition model locally with the scorer's settings.
- `scripts/run_eval.py`, `scripts/summarize.py`, `scripts/status.py`: the local scoreboard; `scripts/dashboard.py` shows runs live in the browser. `scripts/gold_check.py` and `scripts/local_grader.py` make the public tasks gradeable.
- `scripts/kaggle_push.py`, `scripts/grade_patches.py`: run the submission on 31B in a private Kaggle notebook, then grade its patches locally.
- `eval/`: task lists (`sound.txt` = the 104 gradeable tasks, `dev.txt` = 24-task dev set).
- `tools/vllm_ple_offload/`: a local-only vLLM plugin that lets Gemma 4 E-models fit on 8 GB GPUs.
- `stuff-from-kaggle/`: the official getting-started notebook.
- `data/` (gitignored): competition data, wheels and model weights.

## For AI coding agents

Read [AGENTS.md](AGENTS.md) first. It has:
- the rules and harness behaviour that affect the score,
- setup details,
- known issues and the decisions made so far.

## License

MIT, see [LICENSE](LICENSE).
