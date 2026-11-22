"""Sanity check of the loader: render captured steps offline with the served (QAT) model's template,
check the prompt token count against vLLM's usage, and compute the loss on the model's own reply."""
import glob, json, sys, torch
sys.path.insert(0, 'train')
from transformers import AutoTokenizer
QAT = 'data/models/gemma-4-e4b-it-qat-w4a16-ct'
tok = AutoTokenizer.from_pretrained(QAT)
tpl = open(f'{QAT}/chat_template.jinja').read()

def render(q, msgs, gen):
    return tok.apply_chat_template(msgs, tools=q.get('tools'), chat_template=tpl, tokenize=True, add_generation_prompt=gen,
                                   return_dict=False, **(q.get('chat_template_kwargs') or {}))

samples = []
for f in sorted(glob.glob('e4b/results/capture/k25-e4b/*.json')):
    r = json.load(open(f)); q = r['request']
    if 'usage' not in r.get('response', {}): continue
    m = r['response']['choices'][0]['message']
    a = {'role': 'assistant', 'tool_calls': m['tool_calls'], 'reasoning_content': m.get('reasoning'), 'reasoning': m.get('reasoning')}
    p = render(q, q['messages'], True); full = render(q, q['messages'] + [a], False)
    ok = full[:len(p)] == p and len(p) == r['response']['usage']['prompt_tokens'] \
        and len(full) - len(p) == r['response']['usage']['completion_tokens']
    print(f.split('/')[-1], 'prompt', len(p), 'vllm', r['response']['usage']['prompt_tokens'], 'target', len(full) - len(p),
          'completion', r['response']['usage']['completion_tokens'], 'OK' if ok else 'MISMATCH')
    samples.append((full, len(full) - len(p)))

from e4b_load import load_e4b
model = load_e4b(); model.eval()
lm_head = model.lm_head; cap = model.config.get_text_config().final_logit_softcapping
for full, n in samples[:6]:
    ids = torch.tensor([full], device='cuda')
    with torch.no_grad():
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -n - 1:-1]
        lg = torch.tanh(lm_head(h).float() / cap) * cap
        loss = torch.nn.functional.cross_entropy(lg[0], ids[0, -n:])
    print(f'len {len(full)} target {n} loss {loss.item():.3f}')
