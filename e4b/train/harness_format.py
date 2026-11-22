"""Build the exact messages the harness sends, for synthetic training examples.

Uses swegemma's own prompt builder and edit matcher, and the system prompt + tool schemas captured from a
real k25 run (e4b/results/capture/k25-e4b), so a synthetic step looks like a real one token for token.
`python e4b/train/harness_format.py` checks the task message and tree against the captured requests.
"""
import fnmatch, json, re
from pathlib import Path
from types import SimpleNamespace

from swegemma.edit import apply_replacement
from swegemma.harness.agent_runner import _PRUNED_TOP_DIRS, build_agent_prompt

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'
CAPTURE = E4B / 'results/capture/k25-e4b/00000.json'
_req = json.loads(CAPTURE.read_text())['request']
SYSTEM = _req['messages'][0]['content']
TOOLS = _req['tools']
REQUEST_KW = {k: _req[k] for k in ('chat_template_kwargs',)}
TOOL_NAMES = [t['function']['name'] for t in TOOLS]

CONFIG = SimpleNamespace(
    enable_sandbox_testing=True,
    budget=SimpleNamespace(time_minutes=8.0, tool_calls=28, turns=80, cost_usd=None),
    harness=SimpleNamespace(command_timeout_seconds=240, max_stdout_chars=5000, max_file_lines=150,
                            max_file_chars=10000),
    graph_dir=None, embeddings_dir=None)


def tree_from_paths(paths, max_lines=200):
    """Emulate build_workspace_tree_command's `find` pipeline on a list of repo paths (files and dirs).

    The harness writes pytest.ini and conftest.py into /workspace before taking the tree
    (container_setup.py), so both are always listed."""
    paths = set(p.removeprefix('./').strip('/') for p in paths) | {'pytest.ini', 'conftest.py'}
    prune = [f'./{d}/*' for d in _PRUNED_TOP_DIRS]
    rows = []
    for p in paths:
        p = './' + p.removeprefix('./').strip('/')
        parts = p.split('/')
        depth = len(parts) - 1
        if depth < 1 or depth > 3:
            continue
        name = parts[-1]
        if (fnmatch.fnmatchcase(p, './.*') or name.startswith('.') or name.endswith('.pyc')
                or name == '__pycache__' or fnmatch.fnmatchcase(p, '*/__pycache__/*')
                or fnmatch.fnmatchcase(p, './*.egg-info*') or any(fnmatch.fnmatchcase(p, g) for g in prune)):
            continue
        rows.append((depth + 1, p))  # awk NF counts './' as a field
    rows.sort(key=lambda r: (r[0], r[1].encode()))
    return '\n'.join(sorted((p for _, p in rows[:max_lines]), key=str.encode))


def user_message(repo, problem_statement, tree, hints=''):
    task = SimpleNamespace(repo=repo, problem_statement=problem_statement, hints_text=hints, base_commit=None)
    return build_agent_prompt(task, CONFIG, tree, declared_tools=TOOL_NAMES)


def ok(**kw):
    return json.dumps({'status': 'ok', **kw}, ensure_ascii=False)   # as swegemma.tools.base does


def command_result(stdout, max_chars=5000):
    """run_command's JSON for a command that exits 0 with no stderr (swegemma.tools.execution)."""
    return ok(stdout=stdout[:max_chars], stderr='', exit_code=0)


def read_result(content, filepath, start, end, max_lines=150, max_chars=10000):
    """Same logic and JSON as swegemma.tools.workspace.read_file. Returns (json, shown_start, shown_end)."""
    lines = content.splitlines()
    total = len(lines)
    start, end = max(start, 1), min(end, total)
    trunc = False
    if end - start + 1 > max_lines:
        end, trunc = start + max_lines - 1, True
    snippet = '\n'.join(lines[start - 1:end])
    if len(snippet) > max_chars:
        snippet, trunc = snippet[:max_chars], True
    return ok(filepath=filepath, content=snippet, start_line=start, end_line=end, total_lines=total,
              is_truncated=trunc), snippet


def edit_result(content, filepath, old, new):
    """Apply an edit with swegemma's matcher. Returns (new_content, tool json, strategy)."""
    res = apply_replacement(content, old, new, filepath=filepath, allow_multiple=False)
    diff = res.diff[:5000]
    return res.new_content, ok(filepath=filepath, occurrences=res.occurrences, strategy=res.strategy, diff=diff,
                               is_truncated=len(res.diff) > 5000), res.strategy


def call(name, **args):
    return {'type': 'function', 'id': f'call_{name}', 'function': {'name': name, 'arguments': json.dumps(args)}}


def _check():
    import subprocess, tarfile, tempfile
    tasks = {json.loads(l)['instance_id']: json.loads(l) for l in open(ROOT / 'data/competition/tasks.jsonl')}
    for cap, tid in (('00000', 'requests_7205'), ('00010', 'rich_3063')):
        req = json.loads((E4B / f'results/capture/k25-e4b/{cap}.json').read_text())['request']
        want = req['messages'][1]['content']
        t = next(v for v in tasks.values() if v['problem_statement'].strip()[:60] in want)
        with tempfile.TemporaryDirectory() as td:
            tarfile.open(ROOT / f'data/competition/snapshots/{t["instance_id"]}.tgz').extractall(td, filter='data')
            paths = subprocess.run(['find', '.', '-mindepth', '1'], cwd=td, capture_output=True, text=True).stdout.split()
        got = user_message(t['repo'], t['problem_statement'], tree_from_paths(paths), t.get('hints_text') or '')
        print(t['instance_id'], 'task message matches' if got == want else 'MISMATCH')
        if got != want:
            import difflib
            print('\n'.join(list(difflib.unified_diff(want.splitlines(), got.splitlines(), lineterm=''))[:40]))


if __name__ == '__main__':
    _check()
