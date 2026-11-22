"""Can E4B QLoRA train on the 8 GB 5060? Measures peak VRAM and step time per sequence length.

Decoder linears in nf4 on GPU, per-layer-embedding table (2.8B params) on CPU, LoRA on all
7 projections of the language model, gradient checkpointing, and the loss computed only on the
last `--target` positions (logits over 262k vocab for the whole sequence would not fit).

    .venv-train/bin/python e4b/train/feasibility.py --lens 2048 4096 8192 12288 --rank 16
"""
import argparse, time
import torch
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='e4b/data/models/gemma-4-e4b-it')
ap.add_argument('--lens', type=int, nargs='+', default=[2048, 4096, 8192])
ap.add_argument('--target', type=int, default=512)
ap.add_argument('--rank', type=int, default=16)
ap.add_argument('--steps', type=int, default=3)
ap.add_argument('--offload', action='store_true', help='keep saved activations in CPU RAM')
args = ap.parse_args()

import sys; sys.path.insert(0, 'train')
from e4b_load import load_e4b
t0 = time.time()
model = load_e4b(args.model)
print(f'loaded in {time.time()-t0:.0f}s, VRAM {torch.cuda.memory_allocated()/2**30:.2f} GiB', flush=True)
model.config.use_cache = False
for p in model.parameters():
    p.requires_grad_(False)
lcfg = LoraConfig(r=args.rank, lora_alpha=args.rank, lora_dropout=0.0,
                  target_modules=r'.*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)')
model = get_peft_model(model, lcfg)
model.print_trainable_parameters()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads()
model.train()
import bitsandbytes as bnb
opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=1e-4)

base = model.base_model.model           # Gemma4ForConditionalGeneration
lm_head = base.lm_head
softcap = base.config.get_text_config().final_logit_softcapping

def _chunk_loss(h, y):
    logits = lm_head(h).float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    return torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1), reduction='sum')


def loss_on_tail(ids, n_target, chunk=64):
    import contextlib
    ctx = torch.autograd.graph.save_on_cpu(pin_memory=True) if args.offload else contextlib.nullcontext()
    with ctx:
        out = base.model(input_ids=ids, use_cache=False)
    h = out.last_hidden_state[:, -n_target - 1:-1]          # predicts the last n_target tokens
    y = ids[:, -n_target:]
    total = 0.0
    for i in range(0, n_target, chunk):                     # logits never exist for more than `chunk` positions
        total = total + torch.utils.checkpoint.checkpoint(_chunk_loss, h[:, i:i + chunk], y[:, i:i + chunk],
                                                          use_reentrant=False)
    return total / n_target


for L in args.lens:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    ids = torch.randint(100, 200000, (1, L), device='cuda')
    try:
        times = []
        for _ in range(args.steps):
            torch.cuda.synchronize(); t = time.time()
            loss = loss_on_tail(ids, args.target)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(); times.append(time.time() - t)
        print(f'len {L}: ok, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, '
              f'step {min(times):.1f}s, {L/min(times):.0f} tok/s, loss {loss.item():.2f}', flush=True)
    except torch.OutOfMemoryError as e:
        import traceback; traceback.print_exc()
        print(f'len {L}: OOM', flush=True)
        opt.zero_grad(set_to_none=True)
        break
