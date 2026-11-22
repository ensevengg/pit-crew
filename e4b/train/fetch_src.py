"""Fetch, for each kept SWE-rebench task, the repo's file list and the edited source files at base_commit.

Blobless shallow fetch (`--filter=blob:none --depth 1`), so only the tree and the blobs we ask for come down.
Writes e4b/data/train-src/snap/<instance_id>/: tree.txt (all paths), base/<path>, gold/<path> (after the
patch, via `git apply` on just the source files), meta.json. Skips tasks already done.

    .venv/bin/python e4b/train/fetch_src.py [--limit N] [--workers 8]
"""
import argparse, json, re, shutil, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'
SNAP = E4B / 'data/train-src/snap'
EVAL_REPOS = {'fastapi', 'rich', 'requests', 'httpx'}
# Files the harness strips from the patch (AGENTS.md "How a task runs").
TEST = re.compile(r'(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.py$|conftest\.py$)'
                  r'|(^|/)(pytest\.ini|pyproject\.toml|setup\.cfg|tox\.ini)$|\.pth$')
DOC = re.compile(r'\.(md|rst|txt|cfg|toml|ini|yml|yaml|json|in)$|(^|/)(docs?|changelog|changes|news|\.github)/'
                 r'|CHANGELOG|CHANGES|HISTORY|AUTHORS', re.I)


def split_patch(patch: str):
    """{path: diff text} per file."""
    parts = re.split(r'(?m)^(?=diff --git )', patch)
    out = {}
    for p in parts:
        m = re.match(r'diff --git a/(\S+) b/(\S+)', p)
        if m:
            out[m.group(2)] = p
    return out


def select(df):
    keep = []
    for r in df.itertuples():
        if r.repo.split('/')[1].lower() in EVAL_REPOS:
            continue
        files = split_patch(r.patch)
        src = {f: d for f, d in files.items() if not TEST.search(f) and f.endswith('.py')}
        other = [f for f in files if not TEST.search(f) and not f.endswith('.py') and not DOC.search(f)]
        if other or not src or len(src) > 3:
            continue
        if any('/dev/null' in d or 'rename from' in d for d in src.values()):
            continue
        if sum(d.count('\n@@') for d in src.values()) > 8:
            continue
        keep.append((r, src))
    return keep


def git(cwd, *args, inp=None):
    return subprocess.run(['git', *args], cwd=cwd, capture_output=True, check=True, input=inp, timeout=300)


def apply_gold(d: Path, patch: str):
    """gold/ = base/ + the source part of the patch. `patch`, not `git apply`: the snapshot dir is inside
    this repo's worktree, where `git apply` silently skips paths outside the current directory."""
    shutil.rmtree(d / 'gold', ignore_errors=True)
    shutil.copytree(d / 'base', d / 'gold')
    subprocess.run(['patch', '-p1', '-s', '--no-backup-if-mismatch', '-f'], cwd=d / 'gold', input=patch.encode(),
                   capture_output=True, check=True, timeout=60)


def fetch(r, src):
    out = SNAP / r.instance_id
    if (out / 'meta.json').exists():
        if not (out / 'gold_ok').exists():
            apply_gold(out, ''.join(src.values()))
            (out / 'gold_ok').touch()
        return 'cached'
    with tempfile.TemporaryDirectory() as td:
        git(td, 'init', '-q')
        git(td, 'fetch', '-q', '--depth', '1', '--filter=blob:none', f'https://github.com/{r.repo}', r.base_commit)
        tree = git(td, 'ls-tree', '-r', '-t', '--name-only', 'FETCH_HEAD').stdout.decode()
        tmp = out.parent / (out.name + '.tmp')   # not with_suffix: ids like zope.interface-198 collide
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / 'base').mkdir(parents=True)
        (tmp / 'tree.txt').write_text(tree)
        for f in src:
            blob = git(td, 'cat-file', '-p', f'FETCH_HEAD:{f}').stdout
            for d in ('base', 'gold'):
                (tmp / d / f).parent.mkdir(parents=True, exist_ok=True)
                (tmp / d / f).write_bytes(blob)
        # apply only the source-file parts of the gold patch to gold/
        apply_gold(tmp, ''.join(src.values()))
        (tmp / 'meta.json').write_text(json.dumps({
            'instance_id': r.instance_id, 'repo': r.repo, 'base_commit': r.base_commit,
            'problem_statement': r.problem_statement, 'hints_text': r.hints_text,
            'files': list(src), 'patch': ''.join(src.values()),
            'FAIL_TO_PASS': list(r.FAIL_TO_PASS), 'docker_image': r.docker_image, 'license': r.license_name}))
        (tmp / 'gold_ok').touch()
        tmp.rename(out)
    return 'ok'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    df = pd.read_parquet(E4B / 'data/train-src/rebench/filtered.parquet')
    keep = select(df)
    print(f'{len(keep)} tasks selected', flush=True)
    if a.limit:
        keep = keep[:a.limit]
    SNAP.mkdir(parents=True, exist_ok=True)
    stats = {}
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, r, s): r.instance_id for r, s in keep}
        for i, f in enumerate(as_completed(futs)):
            try:
                k = f.result()
            except Exception as e:
                k = 'fail'
                msg = getattr(e, 'stderr', b'') or str(e).encode()
                (SNAP / '_failures.log').open('a').write(f'{futs[f]}\t{msg[-300:]!r}\n')
            stats[k] = stats.get(k, 0) + 1
            if i % 200 == 0:
                print(i, stats, flush=True)
    print('done', stats, flush=True)


if __name__ == '__main__':
    main()
