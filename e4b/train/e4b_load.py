"""Load Gemma 4 E4B for QLoRA on an 8 GB GPU.

The model is loaded in bf16 on CPU, then:
- every nn.Linear inside the language model's decoder layers becomes a bitsandbytes nf4 Linear4bit on the GPU,
- the rest of the language model (embed_tokens/lm_head, norms, per-layer projections) moves to the GPU in bf16,
- the per-layer-embedding table (2.8B params, 5.25 GiB) stays in CPU RAM; its lookup runs on CPU and the
  result is copied to the GPU (same idea as tools/vllm_ple_offload),
- vision and audio towers stay on CPU (unused for text).
"""
import torch
import bitsandbytes as bnb
from torch import nn
from transformers import AutoModelForImageTextToText


def _to_nf4(lin: nn.Linear) -> nn.Module:
    q = bnb.nn.Linear4bit(lin.in_features, lin.out_features, bias=lin.bias is not None,
                          compute_dtype=torch.bfloat16, quant_type='nf4', quant_storage=torch.uint8)
    q.weight = bnb.nn.Params4bit(lin.weight.data, requires_grad=False, quant_type='nf4')
    if lin.bias is not None:
        q.bias = nn.Parameter(lin.bias.data, requires_grad=False)
    return q.cuda()


def load_e4b(path: str = 'e4b/data/models/gemma-4-e4b-it'):
    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map='cpu',
                                                        low_cpu_mem_usage=True)
    lm = model.model.language_model
    for layer in lm.layers:
        for name, mod in list(layer.named_modules()):
            if isinstance(mod, nn.Linear):
                parent = layer.get_submodule(name.rsplit('.', 1)[0]) if '.' in name else layer
                setattr(parent, name.rsplit('.', 1)[-1], _to_nf4(mod))
        layer.cuda()  # norms, scalars, buffers
    ple = lm.embed_tokens_per_layer
    for name, child in lm.named_children():
        if name not in ('layers', 'embed_tokens_per_layer'):
            child.cuda()
    for name, buf in list(lm.named_buffers(recurse=False)):
        setattr(lm, name, buf.cuda())
    for name, p in list(lm.named_parameters(recurse=False)):
        p.data = p.data.cuda()

    ple_forward = ple.forward

    def cpu_lookup(ids):
        return ple_forward(ids.cpu()).to('cuda', non_blocking=True)

    ple.forward = cpu_lookup
    model.lm_head.cuda()  # tied to embed_tokens: already on GPU, this keeps the reference consistent
    model.config.use_cache = False
    return model
