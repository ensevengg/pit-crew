"""Gate: re-render captured requests via vLLM /tokenize; token count must equal usage.prompt_tokens."""
import json, sys, glob, urllib.request
url = sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:8001/tokenize'
ok = bad = 0
for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
    r = json.load(open(f)); q = r['request']
    if 'usage' not in r.get('response', {}): continue
    body = {'model': q['model'], 'messages': q['messages'], 'tools': q.get('tools'),
            'chat_template_kwargs': q.get('chat_template_kwargs'), 'add_generation_prompt': True}
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    n = json.load(urllib.request.urlopen(req))['count']
    want = r['response']['usage']['prompt_tokens']
    ok += n == want; bad += n != want
    if n != want: print(f, n, want)
print('match', ok, 'mismatch', bad)
