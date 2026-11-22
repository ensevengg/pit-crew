# e4b/

All E4B work, kept apart from the 31B submission work. Moved here on 2026-11-17.

| Path | What | In git? |
|---|---|---|
| `train/` | Fine-tuning pipeline: episode building, teacher notes, rendering, `sft.py`, `headroom.py`, `render_rs.py` | yes |
| `scripts/` | Teacher kernel (Kaggle) and MLflow tailers | yes |
| `build/` | Run scripts (`rs-e4b.sh`, `headroom-*.sh`, `e4b-locator-pairs.sh`), E4B submissions (`k22-e4b`, `k25-e4b`), teacher kernel builds | no |
| `results/` | E4B agent runs (`e4b-*`), headroom and rejection-sampling samples, request captures | no |
| `data/` | `train-src/` (SWE-rebench snapshots, repos, episodes, teacher notes), `train/` (rendered rows), `adapters/`, `models/` (training-only checkpoints) | no |
| `research_notes/` | 2026-11-17 fine-tuning review (four helper reports) | no |

- Run everything from the repo root, e.g. `.venv/bin/python e4b/train/headroom.py ...` or `bash e4b/build/headroom-rs.sh`.
- Code resolves its data through `E4B = ROOT / 'e4b'` (`ROOT` is the repo root).
- Shared and left at the root: the served model `data/models/gemma-4-e4b-it-qat-w4a16-ct`, the competition data, `scripts/serve_local.sh`, `scripts/run_eval.py`, and MLflow (`data/mlflow`, unit `mlflow-ui`).
- Status and results: AGENTS.md, section "Fine-tuning".
