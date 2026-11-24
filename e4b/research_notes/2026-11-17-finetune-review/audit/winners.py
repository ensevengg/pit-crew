import json, collections, statistics as st, difflib
eps = {}
for l in open('data/train-src/episodes.jsonl'):
    e = json.loads(l); eps[e['instance_id']] = e
rows = [json.loads(l) for l in open('results/rs/e4b-t06.jsonl')]
by = collections.defaultdict(list)
for r in rows: by[r['instance_id']].append(r)
def feats(e):
    edits = [s['args'] for s in e['steps'] if s['kind'] == 'edit']
    fe = [s['kind'] for s in e['steps']].index('edit')
    pre = e['steps'][:fe]
    chg = []
    for a in edits:
        sm = difflib.SequenceMatcher(None, a['old_string'].splitlines(), a['new_string'].splitlines())
        chg.append(sum(max(i2-i1, j2-j1) for t, i1, i2, j1, j2 in sm.get_opcodes() if t != 'equal'))
    prefix_chars = len(e['user']) + sum(len(s.get('result', '')) + len(json.dumps(s.get('args', {}))) for s in pre)
    return dict(n_edits=len(edits), multifile=len({a['filepath'] for a in edits}) > 1, min_chg=min(chg), max_chg=max(chg), tot_chg=sum(chg),
                n_reads=sum(s['kind'] == 'read' for s in pre), n_search=sum(s['kind'] == 'search' for s in pre),
                prefix_kchars=prefix_chars / 1000, issue_chars=len(e['problem_statement']))
W, L = [], []
for iid, rs in by.items():
    f = feats(eps[iid]); f['wins'] = sum(r['grade'] == 'edit_ok' for r in rs)
    f['grades'] = collections.Counter(r['grade'] for r in rs)
    (W if f['wins'] else L).append(f)
print('episodes', len(W) + len(L), 'with win', len(W))
for k in ['n_edits', 'min_chg', 'max_chg', 'tot_chg', 'n_reads', 'n_search', 'prefix_kchars', 'issue_chars']:
    print(f'{k:14s} win median {st.median(f[k] for f in W):7.1f} mean {st.mean(f[k] for f in W):7.1f} | nowin median {st.median(f[k] for f in L):7.1f} mean {st.mean(f[k] for f in L):7.1f}')
print('multifile share win', sum(f['multifile'] for f in W) / len(W), 'nowin', sum(f['multifile'] for f in L) / len(L))
A = W + L
def rate(sel, name):
    s = [f for f in A if sel(f)]
    if not s: return
    print(f'{name:28s} n={len(s):4d} ep_win={sum(f["wins"]>0 for f in s)/len(s):.0%} sample_ok={sum(f["wins"] for f in s)/(4*len(s)):.1%} not_edit={sum(f["grades"]["not_edit"] for f in s)/(4*len(s)):.0%} other={sum(f["grades"]["edit_other"] for f in s)/(4*len(s)):.0%}')
for n in [1, 2, 3, 4, 5, 6]: rate(lambda f, n=n: f['n_edits'] == n, f'n_edits={n}')
rate(lambda f: f['multifile'], 'multifile'); rate(lambda f: not f['multifile'], 'single file')
for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, 20), (20, 10**6)]: rate(lambda f, lo=lo, hi=hi: lo <= f['min_chg'] < hi + (lo == 0), f'min_chg in [{lo},{hi})')
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 50), (50, 1000)]: rate(lambda f, lo=lo, hi=hi: lo <= f['prefix_kchars'] < hi, f'prefix kchars [{lo},{hi})')
rate(lambda f: f['n_edits'] == 1 and f['tot_chg'] <= 3, '1 edit, <=3 changed lines')
