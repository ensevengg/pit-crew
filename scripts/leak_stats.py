"""Leak metrics for Kaggle notebook runs (results/kaggle-<run>/results) or local ones (any results dir).
Usage: scripts/leak_stats.py k2 k10 results/e4b-k2

Per run: stray files in patches, repro SyntaxErrors, edit failures, read_file misuse, hygiene commands."""
import json,glob,re,sys,os
from pathlib import Path
R=str(Path(__file__).resolve().parent.parent / 'results' / 'kaggle-{}' / 'results')

def stats(d):
    """Leak counts for one results dir; scripts/dashboard.py shows the same numbers."""
    res={json.loads(l)['instance_id']:json.loads(l) for l in open(d+'/task_results.jsonl') if l.strip()}
    stray=nonempty=0
    for p in glob.glob(d+'/patches/*'):
        t=open(p).read()
        if not t.strip(): continue
        nonempty+=1
        new=re.findall(r'diff --git a/(\S+) b/\S+\nnew file mode',t)
        if [n for n in new if '/' not in n or re.search(r'repro|debug|scratch',n)]: stray+=1
    syn=eok=efail=lost=nom=rf=gs=pc=se=0
    for f in glob.glob(d+'/traces/*.json'):
        for s in json.load(open(f))['steps']:
            o=(s.get('observation') or {}).get('content','')
            cmds=' '.join(str(c['arguments'].get('command','')) for c in s.get('tool_calls') or [])
            if ('SyntaxError' in o or 'IndentationError' in o) and 'pytest' not in cmds: syn+=1  # pytest logs can mention it
            for c in s.get('tool_calls') or []:
                a=c['arguments']; n=c['function_name']
                if n=='edit_file':
                    if 'mandatory input parameters' in o: lost+=1; efail+=1
                    elif 'FileEditError' in o: nom+=1; efail+=1
                    elif 'BudgetExceeded' in o: efail+=1
                    else: eok+=1
                if n=='read_file' and re.search(r':\d|\d+-\d+|lines?',a.get('filepath','')): rf+=1
                cmd=a.get('command','') if n=='run_command' else ''
                if 'git status' in cmd: gs+=1
                if 'py_compile' in cmd: pc+=1
                if 'write_text' in cmd and 'replace' in cmd: se+=1
    rows=list(res.values())
    return dict(solved=sum(str(x['resolved']).lower()=='true' for x in rows), stray=stray, nonempty=nonempty, syn=syn,
                eok=eok, efail=efail, lost=lost, nom=nom, rf=rf, gs=gs, pc=pc, se=se,
                empty=sum(int(x['agent_patch_size'])==0 for x in rows),
                agent_s=sum(float(x['duration_seconds']) for x in rows)/len(rows) if rows else 0)

if __name__=='__main__':
    print(f"{'run':6s} {'solved':>6s} {'stray':>9s} {'synerr':>6s} {'edit ok/fail':>12s} {'lost old':>8s} {'nomatch':>7s} {'rf-range':>8s} {'git st':>6s} {'pycomp':>6s} {'script edit':>11s} {'empty':>5s} {'agent s':>7s}")
    for r in sys.argv[1:]:
        d=r if os.path.isdir(r) else R.format(r); x=stats(d)
        print(f"{os.path.basename(r.rstrip('/')):6s} {x['solved']:6d} {x['stray']:4d}/{x['nonempty']:<4d} {x['syn']:6d} {x['eok']:5d}/{x['efail']:<6d} {x['lost']:8d} {x['nom']:7d} {x['rf']:8d} {x['gs']:6d} {x['pc']:6d} {x['se']:11d} {x['empty']:5d} {x['agent_s']:7.0f}")
