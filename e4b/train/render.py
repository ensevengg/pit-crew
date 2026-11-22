"""Render episodes + teacher notes into token ids and a loss mask, through vLLM's /tokenize (exact, see AGENTS.md).

Messages are built the way adk_submission's litellm client sends them: assistant turns carry the note as
`reasoning_content` and `reasoning` plus one tool call, tool turns carry the tool's JSON string. Each
assistant turn k is a target: its tokens are those of render(messages[:k+1]) after render(messages[:k],
add_generation_prompt=True). The whole episode is one sequence, after checking that every turn's render is
a prefix of the full one (the template doesn't rewrite earlier turns).

    # with vLLM serving the QAT model on :8000
    .venv/bin/python e4b/train/render.py --notes e4b/data/train-src/teacher/<run>.notes.jsonl --out e4b/data/train/<name>.jsonl
"""
import argparse, hashlib, json, sys, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import harness_format as hf  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'


def tokenize(url, model, messages, gen):
    body = {'model': model, 'messages': messages, 'tools': hf.TOOLS, 'add_generation_prompt': gen,
            **hf.REQUEST_KW}
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=120))['tokens']


def messages_for(ep, notes):
    msgs = [{'role': 'system', 'content': hf.SYSTEM}, {'role': 'user', 'content': ep['user']}]
    for k, (s, note) in enumerate(zip(ep['steps'], notes)):
        cid = 'chatcmpl-tool-' + hashlib.md5(f'{ep["instance_id"]}/{k}'.encode()).hexdigest()[:16]
        name = {'search': 'run_command', 'read': 'read_file', 'edit': 'edit_file'}[s['kind']]
        msgs.append({'role': 'assistant', 'reasoning_content': note, 'reasoning': note,
                     'tool_calls': [{'type': 'function', 'id': cid,
                                     'function': {'name': name, 'arguments': json.dumps(s['args'])}}]})
        msgs.append({'role': 'tool', 'tool_call_id': cid, 'content': s['result']})
    return msgs


def render(url, model, ep, notes):
    msgs = messages_for(ep, notes)
    full = tokenize(url, model, msgs, False)
    mask = [0] * len(full)
    for k in range(2, len(msgs), 2):                       # assistant turns
        p = tokenize(url, model, msgs[:k], True)
        f = tokenize(url, model, msgs[:k + 1], False)
        if f[:len(p)] != p or full[:len(f)] != f:
            raise ValueError(f'turn {k} does not render as a prefix')
        for i in range(len(p), len(f)):
            mask[i] = 1
    return full, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--notes', type=Path, required=True, help='jsonl of {instance_id, notes: [...]}')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--url', default='http://127.0.0.1:8000/tokenize')
    ap.add_argument('--model', default='gemma-4-e4b-it-qat-w4a16-ct')
    ap.add_argument('--max-len', type=int, default=8192)
    a = ap.parse_args()
    eps = {json.loads(l)['instance_id']: json.loads(l) for l in (E4B / 'data/train-src/episodes.jsonl').open()}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = skipped = 0
    with a.out.open('w') as fh:
        for l in a.notes.open():
            r = json.loads(l)
            ep = eps[r['instance_id']]
            if r.get('hash') != ep['hash'] or len(r['notes']) != len(ep['steps']):
                raise SystemExit(f"{r['instance_id']}: notes were written for another version of the episode")
            ids, mask = render(a.url, a.model, ep, r['notes'])
            if len(ids) > a.max_len:
                skipped += 1
                continue
            fh.write(json.dumps({'instance_id': ep['instance_id'], 'split': ep['split'], 'input_ids': ids,
                                 'loss_mask': mask}) + '\n')
            n += 1
    print(f'{n} rendered, {skipped} over {a.max_len} tokens')


if __name__ == '__main__':
    main()
