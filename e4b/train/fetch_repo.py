"""Sparse checkout of every `.py` file at base_commit, for each fetched task (e4b/train/fetch_src.py).

e4b/train/build_edits.py runs the agent's search command (`git grep -n "name" -- '*.py' | head -20`, the
system prompt's example) in these checkouts, so the search step and its output in an episode are real.
Blobless shallow fetch plus a non-cone sparse checkout of `*.py`: only Python blobs come down.

Writes e4b/data/train-src/repos/<instance_id>/ (a git worktree). Skips tasks already done.

    .venv/bin/python e4b/train/fetch_repo.py [--limit N] [--workers 8]
"""
import argparse, json, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'
SNAP = E4B / 'data/train-src/snap'
REPOS = E4B / 'data/train-src/repos'


def git(cwd, *args):
    return subprocess.run(['git', '-c', 'advice.detachedHead=false', *args], cwd=cwd, capture_output=True,
                          check=True, timeout=600)


def fetch(d: Path):
    out = REPOS / d.name
    if (out / '.done').exists():
        return 'cached'
    meta = json.loads((d / 'meta.json').read_text())
    tmp = REPOS / (d.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    git(tmp, 'init', '-q')
    git(tmp, 'fetch', '-q', '--depth', '1', '--filter=blob:none', f'https://github.com/{meta["repo"]}',
        meta['base_commit'])
    git(tmp, 'sparse-checkout', 'set', '--no-cone', '*.py')
    git(tmp, 'checkout', '-q', 'FETCH_HEAD')
    for f in meta['files']:          # sanity: the checkout must agree with the snapshot
        if (tmp / f).read_bytes() != (d / 'base' / f).read_bytes():
            raise RuntimeError(f'{f} differs from snap/base')
    (tmp / '.done').touch()
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    dirs = sorted(p for p in SNAP.iterdir() if (p / 'meta.json').exists())[:a.limit]
    REPOS.mkdir(parents=True, exist_ok=True)
    stats = {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, d): d.name for d in dirs}
        for i, f in enumerate(as_completed(futs)):
            try:
                k = f.result()
            except Exception as e:
                k = 'fail'
                msg = getattr(e, 'stderr', b'') or str(e).encode()
                with (REPOS / '_failures.log').open('a') as fh:
                    fh.write(f'{futs[f]}\t{msg[-300:]!r}\n')
            stats[k] = stats.get(k, 0) + 1
            if i % 200 == 0:
                print(i, stats, flush=True)
    print('done', stats, flush=True)


if __name__ == '__main__':
    main()
