"""Render rejection-sampled first edits (e4b/train/headroom.py output, grade edit_ok) into training rows.

Each row is the episode up to its first edit (searches and reads with the teacher's notes as earlier
thoughts, no loss) followed by the model's own winning turn: its reasoning and its edit_file call, which is
the only target. At most --per-episode distinct winners are kept per episode, so easy episodes don't dominate.

    # vLLM serving the QAT model on :8000 (only /tokenize is used)
    .venv/bin/python e4b/train/render_rs.py --samples e4b/results/rs/e4b-t06.jsonl --out e4b/data/train/rs-e4b.jsonl
"""
import argparse, collections, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from render import messages_for, tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=Path, nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--notes', type=Path, default=E4B / 'data/train-src/teacher/t6.notes.jsonl')
    ap.add_argument('--per-episode', type=int, default=2)
    ap.add_argument('--max-len', type=int, default=8192)
    ap.add_argument('--url', default='http://127.0.0.1:8000/tokenize')
    ap.add_argument('--model', default='gemma-4-e4b-it-qat-w4a16-ct')
    a = ap.parse_args()
    eps = {json.loads(l)['instance_id']: json.loads(l) for l in (E4B / 'data/train-src/episodes.jsonl').open()}
    notes = {json.loads(l)['instance_id']: json.loads(l) for l in a.notes.open()}
    wins = collections.defaultdict(list)
    for p in a.samples:
        for l in p.open():
            r = json.loads(l)
            if r['grade'] != 'edit_ok' or not r.get('reasoning'):
                continue
            call = r['tool_calls'][0]['function']
            key = (call['arguments'], r['reasoning'])
            if key not in {(w['tool_calls'][0]['function']['arguments'], w['reasoning']) for w in wins[r['instance_id']]}:
                wins[r['instance_id']].append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n = long = 0
    with a.out.open('w') as fh:
        for iid, ws in wins.items():
            ep, nt = eps[iid], notes[iid]
            assert nt['hash'] == ep['hash'] == ws[0].get('hash', ep['hash']), iid
            fe = [s['kind'] for s in ep['steps']].index('edit')
            prefix = messages_for(ep, nt['notes'])[:2 + 2 * fe]
            p_ids = tokenize(a.url, a.model, prefix, True)
            for w in ws[:a.per_episode]:
                call = w['tool_calls'][0]['function']
                cid = 'chatcmpl-tool-' + hashlib.md5(f'{iid}/{fe}'.encode()).hexdigest()[:16]
                turn = {'role': 'assistant', 'reasoning_content': w['reasoning'], 'reasoning': w['reasoning'],
                        'tool_calls': [{'type': 'function', 'id': cid,
                                        'function': {'name': call['name'], 'arguments': call['arguments']}}]}
                full = tokenize(a.url, a.model, prefix + [turn], False)
                if full[:len(p_ids)] != p_ids:
                    raise ValueError(f'{iid}: the winning turn does not render after its prefix')
                if len(full) > a.max_len:
                    long += 1
                    continue
                fh.write(json.dumps({'instance_id': iid, 'split': ep['split'], 'source': 'rs', 'sample': w['sample'],
                                     'input_ids': full, 'loss_mask': [0] * len(p_ids) + [1] * (len(full) - len(p_ids))}) + '\n')
                n += 1
    print(f'{n} rows from {len(wins)} episodes ({sum(len(w) for w in wins.values())} distinct winners), {long} over {a.max_len}')


if __name__ == '__main__':
    main()
