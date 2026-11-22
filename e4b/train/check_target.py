import json, sys, urllib.request
U='http://127.0.0.1:8001/tokenize'
def tok(q, msgs, gen):
    body={'model':q['model'],'messages':msgs,'tools':q.get('tools'),'chat_template_kwargs':q.get('chat_template_kwargs'),'add_generation_prompt':gen,'return_token_strs':True}
    return json.load(urllib.request.urlopen(urllib.request.Request(U,json.dumps(body).encode(),{'Content-Type':'application/json'})))
r=json.load(open(sys.argv[1])); q=r['request']; m=r['response']['choices'][0]['message']
a={'role':'assistant','tool_calls':m['tool_calls'],'reasoning_content':m.get('reasoning'),'reasoning':m.get('reasoning')}
if m.get('content'): a['content']=m['content']
p=tok(q,q['messages'],True); full=tok(q,q['messages']+[a],False)
P=p['tokens']; F=full['tokens']
print('prefix ok', F[:len(P)]==P, len(P), len(F), 'target len', len(F)-len(P), 'completion', r['response']['usage']['completion_tokens'])
print(repr(''.join(full['token_strs'][len(P)-5:])) [:1500])
