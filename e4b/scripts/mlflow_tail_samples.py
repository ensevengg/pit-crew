"""Mirror a e4b/train/headroom.py samples file (rejection sampling or headroom) into MLflow while it grows.

    ~/.local/share/uv/tools/mlflow/bin/python e4b/scripts/mlflow_tail_samples.py e4b/results/rs/<name>.jsonl --total 6224

Every 60 s it logs, against the number of samples done: the share of each grade, episodes with at least one
edit_ok, median output tokens, and samples per minute. Stops when --total samples are in (or runs until killed).
"""
import argparse, collections, json, statistics, time
from pathlib import Path

import mlflow

ap = argparse.ArgumentParser()
ap.add_argument('path', type=Path)
ap.add_argument('--uri', default='http://127.0.0.1:5000')
ap.add_argument('--experiment', default='pit-crew-sampling')
ap.add_argument('--total', type=int, default=0)
a = ap.parse_args()
mlflow.set_tracking_uri(a.uri)
mlflow.set_experiment(a.experiment)
name = a.path.stem
old = mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{name}'", output_format='list')
mlflow.start_run(run_id=old[0].info.run_id) if old else mlflow.start_run(run_name=name)
if not old:
    mlflow.log_params({'file': str(a.path), 'total_samples': a.total})
rows, last_n, last_t = [], -1, time.time()
while True:
    if a.path.exists():
        with a.path.open() as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
    n = len(rows)
    if n and n != last_n:
        c = collections.Counter(r['grade'] for r in rows)
        wins = {r['instance_id'] for r in rows if r['grade'] == 'edit_ok'}
        eps = {r['instance_id'] for r in rows}
        now = time.time()
        m = {f'share_{g}': c[g] / n for g in ('edit_ok', 'edit_other', 'edit_fail', 'wrong_file', 'not_edit', 'error')}
        m.update(edit_ok=c['edit_ok'], episodes_done=len(eps), episodes_with_win=len(wins),
                 share_episodes_with_win=len(wins) / len(eps),
                 median_output_tokens=statistics.median(r['tokens'] for r in rows))
        if last_n >= 0:
            m['samples_per_min'] = (n - last_n) / ((now - last_t) / 60)
        mlflow.log_metrics(m, step=n)
        last_n, last_t = n, now
    if a.total and n >= a.total:
        break
    time.sleep(60)
mlflow.end_run()
