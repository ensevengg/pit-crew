"""vLLM plugin: keep Gemma 4 per-layer embeddings (PLE) in CPU memory.

E2B/E4B carry a bf16 PLE table (4.4 GiB for E2B) that stock vLLM puts on the
GPU, which leaves no room on an 8 GB card. It is a pure row lookup (17.5 KB
per token for E2B), so serving it from host memory costs little and gives
identical outputs.

Local development only: the Kaggle scorer runs stock vLLM.
Needs --enforce-eager (the lookup round-trips through the host).
Set PLE_OFFLOAD=0 to disable.
"""

import os

import torch
import torch.nn.functional as F
from torch import nn


class CpuEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, params_dtype=None, **_):
        super().__init__()
        dtype = params_dtype or torch.get_default_dtype()
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=dtype, device="cpu"),
            requires_grad=False,
        )
        self.weight.weight_loader = self._load_weight

    @staticmethod
    def _load_weight(param, loaded_weight):
        param.data.copy_(loaded_weight)

    def forward(self, input_ids):
        rows = F.embedding(input_ids.cpu(), self.weight)
        return rows.to(input_ids.device)


def register():
    if os.environ.get("PLE_OFFLOAD", "1") == "0":
        return
    from vllm.model_executor.models import gemma4

    original = gemma4.VocabParallelEmbedding
    if getattr(original, "_ple_offload", False):
        return

    def embedding_factory(*args, prefix="", **kwargs):
        if prefix.endswith("embed_tokens_per_layer"):
            return CpuEmbedding(*args, **kwargs)
        return original(*args, prefix=prefix, **kwargs)

    embedding_factory._ple_offload = True
    gemma4.VocabParallelEmbedding = embedding_factory
