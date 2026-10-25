"""Write a zero LoRA adapter (PEFT format) that fits a model checkpoint, for speed tests.

lora_B is all zeros, so the adapter leaves every output unchanged, but vLLM still runs its
LoRA kernels on every token. That isolates what serving an adapter costs on the scorer.
Shapes come from the safetensors headers, so no weights are loaded: compressed-tensors
w4a16 stores `weight_packed` as int32 [out, in / 8].

Targets the attention and MLP projections of the language model, as LoRA training would.

Usage:
  .venv/bin/python scripts/make_dummy_lora.py data/models/gemma-4-e4b-it-qat-w4a16-ct /tmp/dummy --rank 16
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from pathlib import Path

TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
LAYER_RE = re.compile(r'^(model\.language_model\.layers\.\d+\.(?:self_attn|mlp)\.(' + '|'.join(TARGETS)
                      + r'))\.(weight_packed|weight)$')


def linear_shapes(model_dir: Path) -> dict[str, tuple[int, int]]:
    """Module name -> (out_features, in_features) for every targeted language-model linear."""
    shapes = {}
    for f in sorted(model_dir.glob('*.safetensors')):
        with open(f, 'rb') as fh:
            header = json.loads(fh.read(struct.unpack('<Q', fh.read(8))[0]))
        for key, meta in header.items():
            m = LAYER_RE.match(key)
            if not m:
                continue
            out_f, in_f = meta['shape']
            shapes[m.group(1)] = (out_f, in_f * 8 if m.group(3) == 'weight_packed' else in_f)
    return shapes


def make_dummy_lora(model_dir: str | Path, out_dir: str | Path, rank: int = 16) -> dict:
    import torch
    from safetensors.torch import save_file

    model_dir, out_dir = Path(model_dir), Path(out_dir)
    shapes = linear_shapes(model_dir)
    assert shapes, f'no {TARGETS} weights under model.language_model.layers in {model_dir}'
    gen = torch.Generator().manual_seed(0)
    tensors = {}
    for name, (out_f, in_f) in sorted(shapes.items()):
        tensors[f'base_model.model.{name}.lora_A.weight'] = (
            torch.randn(rank, in_f, generator=gen) / in_f ** 0.5).to(torch.bfloat16)
        tensors[f'base_model.model.{name}.lora_B.weight'] = torch.zeros(out_f, rank, dtype=torch.bfloat16)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out_dir / 'adapter_model.safetensors'))
    (out_dir / 'adapter_config.json').write_text(json.dumps({
        'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'r': rank, 'lora_alpha': rank,
        'lora_dropout': 0.0, 'bias': 'none', 'fan_in_fan_out': False, 'use_rslora': False,
        'use_dora': False, 'modules_to_save': None, 'inference_mode': True,
        'base_model_name_or_path': model_dir.name,
        'target_modules': sorted({n.rsplit('.', 1)[1] for n in shapes}),
    }, indent=2))
    size = (out_dir / 'adapter_model.safetensors').stat().st_size
    return {'rank': rank, 'modules': len(shapes), 'mb': round(size / 1e6, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('model_dir', type=Path)
    p.add_argument('out_dir', type=Path)
    p.add_argument('--rank', type=int, default=16)
    args = p.parse_args()
    print(make_dummy_lora(args.model_dir, args.out_dir, args.rank))


if __name__ == '__main__':
    main()
