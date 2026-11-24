import json, random, difflib, sys
eps={}
for l in open('data/train-src/episodes.jsonl'):
    e=json.loads(l); eps[e['instance_id']]=e
def d(a,b):
    return ''.join(list(difflib.unified_diff(a.splitlines(1),b.splitlines(1),n=1))[2:])[:900]
src=sys.argv[1]; n=int(sys.argv[2]); seed=int(sys.argv[3])
rows=[json.loads(l) for l in open(src)]
rows=[r for r in rows if r['grade']=='edit_other']
random.Random(seed).shuffle(rows)
seen=set(); out=[]
for r in rows:
    if r['instance_id'] in seen: continue
    seen.add(r['instance_id']); out.append(r)
    if len(out)>=n: break
for i,r in enumerate(out):
    e=eps[r['instance_id']]
    print('='*30, i, r['instance_id'], 'sample', r['sample'], 'n_edits', e['n_edits'])
    print('ISSUE:', e['problem_statement'][:500].replace('\n',' '))
    for s in e['steps']:
        if s['kind']=='edit':
            a=s['args']; print('GOLD', a['filepath']); print(d(a['old_string'],a['new_string']))
    a=json.loads(r['tool_calls'][0]['function']['arguments'])
    print('MODEL', a['filepath']); print(d(a['old_string'],a['new_string']))
