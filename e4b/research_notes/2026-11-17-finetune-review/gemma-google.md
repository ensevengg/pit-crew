# Gemma- and Google-specific fine-tuning review (2026-11-17)

Scope: train/serve mismatch, Gemma 4 thinking and tool-call fine-tuning, E-model specifics, 31B on TPU, and what Google says about agentic training. "Verified" means checked here, either against local files or against a cited source. "Inference" means my own reading and is not proven.

## 1. Train/serve mismatch

### Verified locally (data/models/, safetensors compared tensor by tensor)

- **Lineage:** the served `gemma-4-e4b-it-qat-w4a16-ct` README lists `base_model: google/gemma-4-E4B-it-qat-q4_0-unquantized`. Same for E2B.
- **Served format:** `quantization_config` is compressed-tensors `pack-quantized`, int4, symmetric, `strategy: group`, `group_size: 32`, `observer: memoryless_minmax`, applied to all `Linear` layers.
  - Vision and audio towers are in `ignore`.
  - The PLE linears (`per_layer_input_gate`, `per_layer_projection`) are quantized too.
- **The w4a16 checkpoint is plain round-to-nearest of the q4_0-unquantized weights:**
  - Scale is `absmax / 7.5` per group of 32 (scale/absmax median 0.1333).
  - Recomputing the int4 codes from the q4_0-unquantized weights with that rule agrees with the shipped codes on 99.99% of elements (`layers.10.mlp.down_proj`).
  - So it is the same QAT checkpoint. Answer to Q1a: yes.
- **But it is not quantized on the grid the QAT trained for:**
  - 66-67% of q4_0-unquantized weights lie within 0.02 of a llama.cpp Q4_0 grid point (scale = signed max / -8). Plain `-it` sits at 7%, which is chance.
  - Only 12-13% lie on the w4a16 grid (absmax/7.5).
  - So QAT pulled the weights toward Q4_0. The w4a16 export then re-quantized them with a different scale rule.
- **Relative weight error (Frobenius), measured on q_proj and down_proj of two layers:**

  | Pair | Relative error |
  |---|---|
  | served w4a16, dequantized, vs q4_0-unquantized | 6.7% |
  | llama.cpp Q4_0 round-to-nearest of q4_0-unquantized vs q4_0-unquantized | 5.0% |
  | our training base, nf4 (bitsandbytes, blocksize 64) of q4_0-unquantized, vs q4_0-unquantized | 9.4-9.6% |
  | **our training base vs the served weights** | **11.0-11.2%** |
  | plain `gemma-4-E4B-it` vs served | 12-51% (down_proj of layer 10: 51%) |

- **Conclusions:**
  - Training on plain `-it` would be badly mismatched (12-51% off). Keep away from it, as the holdout loss (0.875 against 1.31) already showed.
  - Our current QLoRA base (nf4 of q4_0-unquantized) is also further from what vLLM serves than the served model is from its own QAT weights.

### Inference

- **It may have hurt rejection sampling most.**
  - The rejection-sampling (RS) targets were sampled from the served int4 model. On the nf4 base they start at loss 0.23.
  - Part of the adapter's capacity, and part of the 0.23 to 0.16 holdout drop, plausibly goes to making the nf4 model imitate the int4 model. That correction is wrong, or redundant, when the adapter is served on int4.
  - This is untested, but cheap to test (action A1).
- **The literature agrees that quantization mismatch between training and serving costs LoRA quality:**
  - QA-LoRA (arXiv 2309.14717) exists because QLoRA adapters can't be merged into an int4 model without a loss.
  - LoftQ (arXiv 2310.08659) shows QLoRA quality depends on the gap between the quantized and full weights at initialization.
  - I found no Gemma-4-specific report of loss from serving an adapter on a different quantization.
- **What vLLM computes:** int4 weights dequantized in a Marlin-style GEMM, plus the bf16 LoRA path B·A·x through punica (`vllm/lora`, layer wrappers on `ReplicatedLinear`, `QKVParallelLinear`, etc.). So the exact served function is "dequantized ct weights + LoRA". Matching that in training is possible, since the int4 codes and scales are on disk.
- **HF transformers says compressed-tensors models support PEFT fine-tuning** ([transformers docs](https://huggingface.co/docs/transformers/v5.3.0/quantization/compressed_tensors)). I did not test it with Gemma 4.
  - A custom frozen linear is simpler: packed int32 plus bf16 group scales, dequantized per layer in the forward pass.
  - It uses the same memory as nf4 (about 0.53 bytes per parameter with scales).

### vLLM LoRA on Gemma 4 (scorer wheelhouse: vLLM 0.19.1, same as local `.venv`)

- **Known bugs:**
  - [vllm#39815](https://github.com/vllm-project/vllm/issues/39815): Gemma4 LoRA weights zeroed. The cause is the YOCO split (`self_decoder` / `cross_decoder`), which makes each decoder layer reachable under two module names, so `reset_lora` on one name wipes weights set through the other.
  - [vllm#47026](https://github.com/vllm-project/vllm/issues/47026): on vLLM 0.22.0, an E4B LoRA (r16, q/v) gave output identical to the base. It was fixed in a nightly with PR #39816 (99.93% match against HF+PEFT after the fix).
  - [vllm#40693](https://github.com/vllm-project/vllm/issues/40693): "Gemma4ForConditionalGeneration does not support LoRA yet" on 0.19.1 with an Unsloth adapter.
- **Checked in local 0.19.1 source:**
  - `gemma4.py` builds `self_decoder` and `cross_decoder` unconditionally. They hold the same layer objects, as a plain list attribute.
  - `named_modules(remove_duplicate=False)` does yield the alias names (reproduced on a toy module).
  - `_create_lora_modules` skips a module that is already a `BaseLayerWithLoRA`, and `layers.*` is iterated before `self_decoder.*`. So in 0.19.1 the first, adapter-matching name should win and the alias is skipped.
  - Our t6 adapter changed behaviour drastically when served, so the adapter is applied at least largely.
  - **Not verified:** that every layer gets its delta. A logprob parity test (action A1) settles it. Without it, a silently partial adapter can't be ruled out.
- **KV-shared layers:** vLLM wraps 258 modules (42 x 7, minus k/v on the 18 KV-shared layers). That matches HF 5.13.1, which does not create k/v projections on shared layers (`modeling_gemma4.py:1218`) and passes `shared_kv_states` independently of `use_cache`.
  - So the old Gemma 3n/E-model "use_cache=False gives garbage logits" bug does not apply. [Unsloth](https://unsloth.ai/docs/models/gemma-4/train) documents that bug and its fix.
  - `sft.py` uses non-reentrant checkpointing (`use_reentrant: False`), which keeps gradients flowing from the shared layers into the KV-storing layers through the `shared_kv_states` dict.
  - With reentrant checkpointing those gradients would silently drop. That is inference from the code, not tested; keep it non-reentrant.
- **PLE:** [vllm PR #65989](https://github.com/vllm-project/vllm/pull/65989) fixes PLE under pipeline parallelism only. The scorer runs TP=4 with no PP, so it does not apply.

## 2. Gemma 4 thinking and tool-call fine-tuning: what Google and the main tooling say

- **Format** (tech report Table 11, [prompt formatting](https://gemma.ai/get-started/prompt-formatting/)):
  - Thinking is turned on by `<|think|>` in the system turn. Thoughts are written as `<|channel>thought ...<channel|>`.
  - Calls are `<|tool_call>call:name{k:<|"|>v<|"|>}<tool_call|>`. Responses are `<|tool_response>response:name{...}<tool_response|>`, and `<|tool_response>` acts as a stop sequence.
  - IT models end with `<turn|>`, and fine-tuning must keep the IT end tokens (tech report section 3).
- **Thoughts in history:** strip them across user turns, but "if one model turn includes tool calls, thoughts must not be removed between those function calls".
  - For long agents, Google suggests summarizing earlier thoughts as plain text.
  - The served template (`chat_template.jinja:237-240`) renders `reasoning_content` only for assistant messages after the last user message that carry `tool_calls`. That is what our renderer reproduces, verified 10 of 10 via `/tokenize`.
- **Google's fine-tuning tip:** add an empty thought channel when training the large models (26B-A4B, 31B) on non-thinking data ([prompt formatting](https://gemma.ai/get-started/prompt-formatting/)). There is no official guide for fine-tuning thinking plus tool calls.
- **Google's QLoRA guide** ([gemma.ai/tuning/qlora](https://gemma.ai/tuning/qlora/)):
  - Setup: E2B pretrained base, r16, alpha 16, dropout 0.05, lr 2e-4 constant, 3 epochs, nf4 with double quantization, 1,000 text-to-SQL rows.
  - It has no thinking, no tool calls, and `modules_to_save: [lm_head, embed_tokens]`, which our adapter can't use (vLLM serves only LoRA A/B).
  - The sidebar lists "Tool calling", "FunctionGemma fine-tuning" and an "Agent Skill (gemma-trainer)". None covers thinking agents.
- **[Unsloth Gemma 4 guide](https://unsloth.ai/docs/models/gemma-4/train):**
  - Settings: r8/alpha8 (text) or r32/alpha32 (vision), lr 2e-4, or 2e-5 for long runs; masks with `train_on_responses_only` on `<|turn>model\n`.
  - "Keep at least 75% reasoning-style examples" to preserve thinking.
  - Uses the non-thinking `gemma-4` template for the small models.
  - Its advice to "keep only the final visible answer in history" is for chat, not tool loops, and conflicts with Google's tool-loop rule. Follow Google.
- **A pitfall seen in community TRL write-ups:** `assistant_only_loss=True` fails because the Gemma 4 template lacks `{% generation %}` markers ([dev.to](https://dev.to/pulkitgovrani/fine-tuning-gemma-4-for-function-calling-with-trls-new-multimodal-tool-support-4ghf)). Our own mask avoids this.
- **Reasoning collapse:**
  - A NeurIPS 2026 poster ("Reasoning-Trace Collapse", [link](https://neurips.cc/virtual/2026/poster/139406)) reports that standard SFT quickly suppresses valid reasoning, and that loss masking mitigates it. This matches our t6 result: 4,683 to 352 characters of reasoning after training on short teacher notes.
  - Inference: fixing it means putting the model's own long reasoning in the targets, or masking the thought span and training only the call. RS did the first and kept reasoning length.
- **Final-logit softcapping:** E4B config has `final_logit_softcapping: 30.0`. `sft.py` applies `tanh(x/30)*30` in its chunked loss, which is correct. `attn_logit_softcapping` is null.
- **Loss on stop tokens:** the target should end with the token vLLM stops on after a tool call (the call closes with `<tool_call|>`, and the template then expects `<|tool_response>`). `check_target.py` already verified the suffix length matches real completions, so this is fine.
- **Tool responses are out of distribution (verified in the template):**
  - The harness sends each tool result as a JSON string. The template renders a string response as `response:read_file{value:<|"|>{"status": "success", "content": "...\n..."}<|"|>}`.
  - Google's native examples use a mapping (`response:name{key:<|"|>raw text<|"|>,...}`), where code would arrive unescaped.
  - So in our harness Gemma reads every file as JSON-escaped text inside a `value` string. Google's examples suggest it was trained mostly on the native mapping form; that is inference.
  - A LoRA trained on harness-format episodes is the one place this mismatch can be adapted to. Our renders already use the harness format, so keep that.

## 3. E-model specifics (E4B: 42 layers, 18 KV-shared, PLE width 256, sliding window 512, 7 full-attention layers)

- **PLE:**
  - The big `embed_tokens_per_layer` table is an embedding. vLLM serves no LoRA on it, and Google's guide only saves `embed_tokens` / `lm_head` via `modules_to_save`, which our submission can't use.
  - `per_layer_input_gate` (2560 to 256) and `per_layer_projection` (256 to 2560) are `ReplicatedLinear` in vLLM 0.19.1, so LoRA on them would load in principle.
  - Inference: they are tiny, and nobody reports gains from targeting them. Not worth the risk of a load failure; leave them out.
- **MatFormer:** not exposed for fine-tuning in any guide I found. No action.
- **E4B agentic results:**
  - Tech report Table 5 (thinking): E4B Terminal-Bench Hard 8.0 against 31B 36.0; Tau2 retail 67.1 against 86.4; LiveCodeBench 52.0 against 80.0. The report gives no SWE-bench numbers and does not describe a scaffold.
  - Community E4B fine-tunes for tool use or agents (roshangrewal toolcall r64 on 78k rows, RedTeamLab Sol-Traces, Maq-1.0-4B-SWE) report no SWE-style benchmark. The one measured coding gain is HumanEval-50, 34 to 42, by josephmayo.
  - I found no public evidence of an E4B LoRA improving SWE-bench-style resolution.

## 4. 31B on Kaggle TPU (settled no-go for submission; facts only)

- **TPU type:** unverified. A third-party script says Kaggle's accelerator string is `TpuV6E8` as of 2026-05 ([cuilabs push script](https://huggingface.co/spaces/cuilabs/bee/blob/main/scripts/push_kaggle_tpu_kernel.py)). Kaggle's docs page returned no body text.
- **Working path:** JAX + Tunix + Qwix LoRA of 31B (arXiv [2605.25645](https://arxiv.org/html/2605.25645), [h2loop/gemma-tpu](https://github.com/h2loop/gemma-tpu), research-only licence).
  - It trained on v5p-8 and served on v6e-8, with a merge step from Orbax to safetensors.
  - Tunix fuses k/v into `kv_einsum`, so a PEFT export has to split it.
  - The 97 GB boot disk can't hold the 62.5 GB checkpoint next to the OS. Kaggle limits will differ; check them.
  - The paper does not cover keras-hub.
- **No new evidence against the decode tax.** There is no vLLM flag that removes the LoRA overhead, and merged weights are not allowed (one stock base model per submission). The no-go stands.

## 5. What Google says about agentic training

- **The tech report (arXiv [2607.02770](https://arxiv.org/abs/2607.02770)) says little:**
  - Post-training is "similar to Gemma 3" plus a thinking mode.
  - It describes no agentic or SWE RL, no coding-agent scaffold, and no SWE-bench numbers. The agentic results are Tau2 and Terminal-Bench Hard.
  - QAT targets mobile per-channel int2/int4 and blockwise Q4_0. **The report never mentions a w4a16 or compressed-tensors QAT target**, which is consistent with the grid finding in section 1.
- **Format we may mismatch:**
  - Tool responses as JSON strings in `value` (section 2). Fixed by the harness; a LoRA can adapt to it.
  - Harness argument order: arguments are sorted alphabetically by the template (known, in AGENTS.md).
  - Nothing in the report suggests a different native agent scaffold to copy.

## Ranked actions

1. **A1. Measure the mismatch before more training.** (Confidence the measurement is worth it: high. Confidence it explains the flat RS result: low-medium.)
   - What: score the 20 RS holdout rows and 4 t6 holdout episodes under three setups:
     - (a) the current nf4 base;
     - (b) a base built from the dequantized w4a16 weights (a custom int4 linear, or the dequantized ct weights in bf16 on CPU for a few sequences);
     - (c) vLLM's prompt logprobs for the same tokens (`prompt_logprobs`), with and without `e4b-rs-r16`.
   - Why: (a) against (c-base) shows how far training sees a different model; (c-LoRA) against (b+LoRA) checks that vLLM 0.19.1 applies the full adapter (bug #39815 family).
   - Cost: about 2 h of coding, under 1 h of GPU.
   - Expected effect: decides whether A2 is worth doing.
2. **A2. Train on the exact served weights ("ct-QLoRA").** (Confidence: medium that it helps, low on how much.)
   - What: replace the bnb nf4 linears with a frozen module that holds the shipped `weight_packed` and `weight_scale` and dequantizes per forward pass. Same VRAM as nf4.
   - Then re-run RS training (387 rows, 2 epochs, about 4 h) and headroom (about 1.5 h).
   - Why: it removes the 11% weight gap. Training then equals serving up to bf16 noise.
   - Cost: 3-4 h of coding, about 6 h of GPU.
   - Expected effect: unknown, likely small. Its value is mostly removing a confounder from every later experiment.
3. **A3. Keep thoughts out of the loss, or make them the model's own.** (Confidence: high on the mechanism, medium on the gain.)
   - What: for any SFT on teacher episodes, mask the thought span. Train only on the tool call, and use teacher notes only as context.
   - Why: the t6 reasoning collapse matches the published reasoning-trace-collapse result, where masking mitigates it.
   - Cost: 0.5 h of coding plus one 9 h run.
   - Expected effect: it can at best recover base-level reasoning while teaching harness-format calls. That is likely around base headroom, not a clear gain.
4. **A4. If RS continues, make it iterative and harder.** (Confidence: medium.)
   - Why: own-sample targets start at loss 0.23 and cluster on easy episodes, so one round barely moves the model, as expected.
   - What: two or more rounds; sample with the new adapter at T 0.8-1.0 on episodes it fails; cap winners per episode at 1; weight toward multi-hunk episodes.
   - Cost: about 6-8 h of GPU per round.
   - Expected effect: +0-2 points of first-edit accuracy per round on the holdout.
5. **A5. Don't add PLE, embeddings or `lm_head` to the LoRA, and don't switch to the plain `-it` base.** No cost. Confidence high.
6. **A6. Kaggle TPU:** only worth using for E4B, if local 8 GB throughput becomes the bottleneck. Converting a JAX/Tunix setup to the w4a16 base is more work than A2. Confidence medium. Skip unless A2 fails on speed.

## Sources

- Served and training checkpoints, local: `data/models/gemma-4-e4b-it-qat-w4a16-ct/{config.json,README.md,chat_template.jinja}`, `data/models/gemma-4-e4b-it-qat-q4_0-unquantized/`
- vLLM 0.19.1 source: `.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py`, `vllm/lora/model_manager.py`
- HF 5.13.1: `.venv-train/.../transformers/models/gemma4/modeling_gemma4.py`
- [Gemma 4 Technical Report, arXiv 2607.02770](https://arxiv.org/abs/2607.02770)
- [Gemma 4 prompt formatting](https://gemma.ai/get-started/prompt-formatting/)
- [Gemma QLoRA guide](https://gemma.ai/tuning/qlora/)
- [Unsloth Gemma 4 training guide](https://unsloth.ai/docs/models/gemma-4/train)
- vLLM issues: [#39815](https://github.com/vllm-project/vllm/issues/39815), [#47026](https://github.com/vllm-project/vllm/issues/47026), [#40693](https://github.com/vllm-project/vllm/issues/40693), [PR #65989](https://github.com/vllm-project/vllm/pull/65989)
- [Transformers compressed-tensors docs](https://huggingface.co/docs/transformers/v5.3.0/quantization/compressed_tensors)
- [Reasoning-Trace Collapse, NeurIPS 2026 poster](https://neurips.cc/virtual/2026/poster/139406)
- [arXiv 2605.25645 (Gemma 4 31B on TPU)](https://arxiv.org/html/2605.25645), [h2loop/gemma-tpu](https://github.com/h2loop/gemma-tpu)
- QA-LoRA arXiv 2309.14717; LoftQ arXiv 2310.08659
