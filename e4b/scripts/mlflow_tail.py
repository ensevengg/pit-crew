"""Follow a e4b/train/sft.py log.jsonl and mirror it into MLflow, so a run can be watched without touching the trainer.

    ~/.local/share/uv/tools/mlflow/bin/python e4b/scripts/mlflow_tail.py e4b/data/adapters/<run> [--uri http://127.0.0.1:5000]

Re-reads the log from the start on every launch into a fresh MLflow run named after the adapter folder
(an existing run with that name is reused), then follows it until the trainer writes the final eval.
"""
import argparse, json, time
from pathlib import Path

import mlflow

ap = argparse.ArgumentParser()
ap.add_argument('run_dir', type=Path)
ap.add_argument('--uri', default='http://127.0.0.1:5000')
ap.add_argument('--experiment', default='pit-crew-sft')
a = ap.parse_args()

mlflow.set_tracking_uri(a.uri)
mlflow.set_experiment(a.experiment)
name = a.run_dir.name
old = mlflow.search_runs(filter_string=f"tags.mlflow.runName = '{name}'", output_format='list')
run = mlflow.start_run(run_id=old[0].info.run_id) if old else mlflow.start_run(run_name=name)
log = a.run_dir / 'log.jsonl'
while not log.exists():
    time.sleep(5)

n_steps, seen_params = None, bool(old)
with log.open() as fh:
    while True:
        line = fh.readline()
        if not line:
            time.sleep(10)
            continue
        r = json.loads(line)
        ev = r.get('event')
        if ev == 'data':
            n_steps = r['optimizer_steps']
            if not seen_params:
                mlflow.log_params({k: v for k, v in r.items() if k not in ('event', 'time')})
                seen_params = True
        elif ev == 'loaded' and not old:
            mlflow.log_params({'lora_params': r['lora_params']})
        elif ev == 'step':
            s = r['step']
            mlflow.log_metrics({'train_loss': r['loss'], 'grad_norm': r['gnorm'], 'lr': float(r['lr']),
                                'step_seconds': r['seconds'], 'tok_per_s': r['tok_s'],
                                'peak_vram_gib': r['peak_gib']}, step=s)
        elif ev == 'eval':
            mlflow.log_metric('holdout_loss', r['holdout_loss'], step=r['step'])
            if n_steps and r['step'] >= n_steps:
                break
        elif ev == 'oom':
            mlflow.log_metric('oom', 1)
mlflow.end_run()
