"""E4B localisation: for failed task runs, did the agent read a gold file, first-edit a gold file, and did its final patch overlap gold hunks?"""
import json, re, sys, collections, pathlib
def hunks(patch):
    out = collections.defaultdict(list); cur = None
    for l in patch.splitlines():
        m = re.match(r'^\+\+\+ b/(\S+)', l)
        if m: cur = m.group(1); continue
        m = re.match(r'^@@ -(\d+)(?:,(\d+))?', l)
        if m and cur:
            s = int(m.group(1)); n = int(m.group(2) or 1); out[cur].append((s, s + max(n, 1)))
    return out
gold = {}
for line in open('data/competition/tasks.jsonl'):
    d = json.loads(line)
    gold[d['instance_id']] = {f: h for f, h in hunks(d.get('patch', '')).items() if 'test' not in f}
T = collections.Counter()
for rd in sys.argv[1:]:
    rd = pathlib.Path(rd); C = collections.Counter()
    for l in open(rd / 'task_results.jsonl'):
        r = json.loads(l); tid = r['instance_id']; g = gold[tid]
        tp = rd / 'traces' / f'trace_{tid}.json'
        if not tp.exists(): continue
        t = json.load(open(tp))
        read_gold = False; first_edit_file = None
        for s in t['steps']:
            for tc in s.get('tool_calls') or []:
                a = tc.get('arguments') or {}
                if tc['function_name'] == 'read_file' and a.get('filepath', '').replace('/workspace/', '').strip('`') in g: read_gold = True
                if tc['function_name'] == 'run_command' and any(f in a.get('command', '') for f in g) and re.search(r'\b(cat|sed|head|grep -n)', a.get('command', '')): read_gold = True
                if tc['function_name'] == 'edit_file' and first_edit_file is None:
                    first_edit_file = a.get('filepath', '').replace('/workspace/', '')
        pp = rd / 'patches' / f'{tid}.diff'
        if not pp.exists(): pp = next((rd / 'patches').glob(f'{tid}*'), None)
        patch = open(pp).read() if pp else ''
        ph = {f: h for f, h in hunks(patch).items() if 'test' not in f}
        C['runs'] += 1
        if r['resolved']: C['solved'] += 1; continue
        C['failed'] += 1
        if not ph: C['f_empty_or_test_only'] += 1; key = 'empty'
        elif not set(ph) & set(g): key = 'wrong_file'
        else:
            ov = any(a < d and c < b for f in set(ph) & set(g) for a, b in ph[f] for c, d in g[f])
            key = 'gold_file_overlap' if ov else 'gold_file_no_overlap'
        C['f_' + key] += 1
        C[f'f_{key}_readgold' if read_gold else f'f_{key}_noreadgold'] += 1
        if first_edit_file is not None:
            C['f_firstedit_gold' if first_edit_file in g else 'f_firstedit_nongold'] += 1
    print(rd.name, dict(sorted(C.items())))
    T.update(C)
print('TOTAL', dict(sorted(T.items())))
