"""QLoRA SFT of Gemma 4 E4B on rendered episodes (e4b/train/render.py output), on the 8 GB 5060.

Loads the model with e4b/train/e4b_load.py (nf4 decoder linears on GPU, PLE table on CPU), LoRA on all 7
projections of the language model, batch of one sequence, gradient accumulation, 8-bit AdamW, cosine LR.
Loss is the mean over the target tokens (loss_mask == 1: every assistant turn), computed in checkpointed
64-token chunks so full-vocab logits never exist for more than 64 positions.

Episodes longer than --max-len are cut at the end of an assistant turn; a cut episode is kept only if it
still contains its first edit turn. Sequences longer than --offload-above keep saved activations in CPU RAM.

    .venv-train/bin/python e4b/train/sft.py --data e4b/data/train/t6.all.jsonl --model e4b/data/models/<base> --out e4b/data/adapters/<name>
"""
import argparse, contextlib, json, math, random, sys, time
from pathlib import Path

import os
os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
import torch

ROOT = Path(__file__).resolve().parents[2]  # repo root
E4B = ROOT / 'e4b'
sys.path.insert(0, str(Path(__file__).parent))


def spans(mask):
    """[start, end) of each run of 1s: one per assistant turn, in order."""
    out, s = [], None
    for i, m in enumerate(mask + [0]):
        if m and s is None:
            s = i
        elif not m and s is not None:
            out.append((s, i)); s = None
    return out


def load_rows(paths, eps, max_len):
    rows, stats = {'train': [], 'holdout': []}, {'kept': 0, 'cut': 0, 'dropped': 0}
    for l in (l for p in paths for l in open(p)):
        r = json.loads(l)
        ids, mask = r['input_ids'], r['loss_mask']
        if r.get('source') == 'rs':                      # one target turn (the first edit): keep or drop whole
            if len(ids) > max_len:
                stats['dropped'] += 1
                continue
            stats['kept'] += 1
            rows[r['split']].append({'id': r['instance_id'], 'ids': ids, 'mask': mask})
            continue
        sp = spans(mask)
        kinds = [s['kind'] for s in eps[r['instance_id']]['steps']]
        assert len(sp) == len(kinds), r['instance_id']
        if len(ids) > max_len:
            keep = [k for k, (_, e) in enumerate(sp) if e <= max_len]
            first_edit = kinds.index('edit')
            if not keep or keep[-1] < first_edit:
                stats['dropped'] += 1
                continue
            end = sp[keep[-1]][1]
            ids, mask = ids[:end], mask[:end]
            stats['cut'] += 1
        else:
            stats['kept'] += 1
        rows[r['split']].append({'id': r['instance_id'], 'ids': ids, 'mask': mask})
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, nargs='+', required=True)
    ap.add_argument('--model', default='e4b/data/models/gemma-4-e4b-it-qat-q4_0-unquantized')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--max-len', type=int, default=8192)
    ap.add_argument('--offload-above', type=int, default=5120)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--alpha', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--accum', type=int, default=8)
    ap.add_argument('--epochs', type=float, default=1.0)
    ap.add_argument('--limit', type=int, default=0, help='use only the first N train rows (smoke test)')
    ap.add_argument('--eval-limit', type=int, default=0, help='use only the first N holdout rows')
    ap.add_argument('--eval-every', type=int, default=0, help='optimizer steps between holdout evals (0: start and end)')
    ap.add_argument('--save-every', type=int, default=25)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    eps = {json.loads(l)['instance_id']: json.loads(l) for l in (E4B / 'data/train-src/episodes.jsonl').open()}
    rows, stats = load_rows(a.data, eps, a.max_len)
    del eps
    train, hold = rows['train'], rows['holdout']
    random.Random(a.seed).shuffle(train)
    if a.limit:
        train = train[:a.limit]
    if a.eval_limit:
        hold = hold[:a.eval_limit]
    n_steps = math.ceil(len(train) * a.epochs / a.accum)
    a.out.mkdir(parents=True, exist_ok=True)
    log = (a.out / 'log.jsonl').open('a')

    def emit(**kw):
        kw['time'] = time.strftime('%H:%M:%S')
        print(json.dumps(kw), flush=True)
        log.write(json.dumps(kw) + '\n'); log.flush()

    emit(event='data', train=len(train), holdout=len(hold), optimizer_steps=n_steps, **stats,
         train_tokens=sum(len(r['ids']) for r in train), target_tokens=sum(sum(r['mask']) for r in train))

    from peft import LoraConfig, get_peft_model
    import bitsandbytes as bnb
    from e4b_load import load_e4b

    t0 = time.time()
    model = load_e4b(a.model)
    for p in model.parameters():
        p.requires_grad_(False)
    lcfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0,
                      target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)')
    model = get_peft_model(model, lcfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    emit(event='loaded', seconds=round(time.time() - t0), vram_gib=round(torch.cuda.memory_allocated() / 2**30, 2),
         lora_params=sum(p.numel() for p in params))
    opt = bnb.optim.AdamW8bit(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, n_steps)))))

    base = model.base_model.model
    lm_head = base.lm_head
    softcap = base.config.get_text_config().final_logit_softcapping

    def chunk_loss(h, y):
        logits = lm_head(h).float()
        if softcap:
            logits = torch.tanh(logits / softcap) * softcap
        return torch.nn.functional.cross_entropy(logits, y, reduction='sum')

    def seq_loss(r, grad, force_offload=False):
        ids = torch.tensor([r['ids']], device='cuda')
        tgt = torch.tensor([i for i, m in enumerate(r['mask']) if m], device='cuda')
        off = (torch.autograd.graph.save_on_cpu(pin_memory=True)
               if grad and (force_offload or len(r['ids']) > a.offload_above) else contextlib.nullcontext())
        with off:
            h = base.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        h, y = h[tgt - 1], ids[0, tgt]
        total = 0.0
        for i in range(0, len(tgt), 64):
            if grad:
                total = total + torch.utils.checkpoint.checkpoint(chunk_loss, h[i:i + 64], y[i:i + 64],
                                                                  use_reentrant=False)
            else:
                total = total + chunk_loss(h[i:i + 64], y[i:i + 64])
        return total, len(tgt)

    def evaluate(step):
        model.eval()
        tot = n = 0
        t = time.time()
        with torch.no_grad():
            for r in hold:
                s, k = seq_loss(r, False)
                tot += s.item(); n += k
        model.train()
        emit(event='eval', step=step, holdout_loss=round(tot / n, 4), seconds=round(time.time() - t))

    model.train()
    evaluate(0)
    step, i, t_step = 0, 0, time.time()
    acc_loss = acc_n = acc_tok = 0
    order = (train * math.ceil(a.epochs))[:n_steps * a.accum]
    while step < n_steps:
        batch = order[i:i + a.accum]; i += a.accum
        n_tgt = sum(sum(r['mask']) for r in batch)
        for r in batch:
            for force in (False, True):
                try:
                    s, k = seq_loss(r, True, force)
                    (s / n_tgt).backward()
                    acc_loss += s.item(); acc_n += k; acc_tok += len(r['ids'])
                    break
                except torch.OutOfMemoryError:
                    s = None
                    torch.cuda.empty_cache()
                    emit(event='oom', id=r['id'], len=len(r['ids']), offload=force)
        gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        dt = time.time() - t_step; t_step = time.time()
        emit(event='step', step=step, of=n_steps, loss=round(acc_loss / acc_n, 4), gnorm=round(gnorm, 3),
             lr=f'{sched.get_last_lr()[0]:.2e}', seconds=round(dt, 1), tok_s=round(acc_tok / dt),
             peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        acc_loss = acc_n = acc_tok = 0
        torch.cuda.reset_peak_memory_stats()
        if a.save_every and step % a.save_every == 0:
            model.save_pretrained(a.out / 'last')
        if a.eval_every and step % a.eval_every == 0 and step < n_steps:
            evaluate(step)
    model.save_pretrained(a.out / 'final')
    evaluate(step)


if __name__ == '__main__':
    main()
