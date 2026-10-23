# Research: improving small-model coding agents via prompts, tool design, and tool-call efficiency

*Written 2026-10-24. Four research sweeps over primary sources (papers, vendor engineering blogs, harness source code), synthesised here. Evidence labels: **[S]** strong (peer-reviewed paper, multi-run published numbers, or primary vendor docs), **[M]** medium (primary source, number seen via snippet/secondary rendering), **[W]** weak (single-source, community, or unverified). Kaggle pages are JS-blocked to fetching, so competition community content could not be re-verified today — what we already have in AGENTS.md stands.*

*Question: how do companies make small/medium models (≤32B) better at reasoning and coding through system prompts, tool design, and tool-call efficiency — no fine-tuning? Mapped to our measured failure modes at the end.*

## TL;DR — the 12 evidence-backed moves for our 31B agent

1. **Escape-aware edit rules + one worked edit example.** The double-JSON-escaped tool output is an extreme point on an axis that measurably costs open-weight models ~18-26pp of tool-calling accuracy (Natural Language Tools). Prompt rules: escapes you see are not in the file; never copy an escaped substring into `edit_file`; prefer edit boundaries on lines without quotes; on a failed match, re-read that range once and retype.
2. **Read in big windows, once. Never re-read.** SWE-agent's ablation: 30-line windows 14.3% vs 100-line windows 18.0% vs full-file 12.7%. Re-reading is the single largest measured waste in SWE-bench agents (SWE-Effi) and in our k1 traces (130/337 reads were re-reads). Pair with a probe cap (~6 reads before the first edit).
3. **Grep-first localization; search results as compact hit lists, not browse loops.** ACI: no search 15.7%, naive iterative search 12.0%, summarized one-shot search 18.0%. Embedding-first navigation collapsed to 1.31-2.67%.
4. **Promptable lint guardrail: `python -m py_compile` after every edit.** SWE-agent's edit+linting guardrail is worth +3.0pp (18.0 vs 15.0). We can't intercept edits; we can make the model check.
5. **A THOUGHT before every tool call; keep thinking in the thinking channel.** mini-swe-agent mandates "THOUGHT then exactly ONE action"; Google's Gemma 4 docs say thinking before tool calls "boosts accuracy"; Terminus-2's interleaved-thinking recipe took an 8B trained agent to 54%. Mandating long *visible* CoT is not supported (see §1).
6. **Repro discipline:** write the repro script once, iterate by *editing* it; after two failed repro runs the next call must be a read or an edit (k2 rule — now backed by the self-correction literature: reflection only helps when it is routed to new evidence).
7. **Empty-patch guard + self-verify before submit.** 9/40 empty patches is the cheapest recoverable points. Agentless-style n=1 validation: run the repro or targeted tests before `submit_patch` (get_status/submit_patch are free).
8. **Retire `write_file` or restrict it to new files under /tmp.** Whole-file rewrites are structurally unsafe with a 150-line read cap (our own 1,100-line → 3-line incident).
9. **Keep 6 min; A/B `max_tool_calls` 40.** The call cap binds more than time (15/40 tasks exhausted calls; time almost never). Mini-roulette: returns flatten ~50 steps; Qwen3-32B medians ~15 turns. Never revisit 8 min.
10. **Parallel/batched calls: standing rule, not a one-line mention.** VibeKanban's <19 steps/task needed an efficiency reminder injected after *every* single-call step. [W] for 31B emitting multi-calls reliably — A/B on dev24.
11. **Sub-agent explorer: hold.** Pattern is [S] (Anthropic's dirty-context→1-2k summary), but NanoHarness found task-specific subagents +5.9pp while *general-purpose* subagents were negative, and our sub-agent is the same 31B with the same defects. Only worth an A/B if traces show main context drowning.
12. **The big lever stays LoRA-on-trajectories.** Every ≤32B model above ~37% on SWE-bench Verified is *trained* (OpenHands-LM-32B 37.2, SWE-agent-LM-32B 40.2, DeepSWE 42.2, OpenThinker-Agent 54.0); the same-class bases with prompting-only scaffolds sit at 9-15%. Mind the LoRA-on-QAT composition (LoRA-Inlaid).

---

## 1. System prompts for small models

### 1.1 What works (strong evidence)

- **CoT-from-prompting only pays off above a scale threshold, and can hurt.** Wei et al. 2022 (arXiv:2201.11903): CoT gains are emergent with scale; small models produce "illogical chains". arXiv:2410.21333: explicit CoT instructions *reduce* accuracy on symbolic/pattern-matching task classes. Wharton GAIL (2025): on modern mid-size models CoT gains "rarely justify the time cost". For us: put deliberation in `thinking_budget`, not in mandated visible step-by-step text.
- **Chain of Draft** (arXiv:2502.00934, Zoom): "at most 5 words per step" matches CoT accuracy at **7.6% of the tokens**. Sketch-of-Thought (arXiv:2503.01141): ~76% token cut, no loss. **Caveat:** CoD on software-engineering tasks (arXiv:2506.10987) hurts accuracy on the hard ones — constrain plan verbosity, never verification.
- **Token-budget prompting works zero-shot** (TALE, arXiv:2412.18547, ACL 2025 Findings): "reason in fewer than N tokens" cut output 60-70% at no accuracy loss. s1 budget forcing (arXiv:2501.19393) and L1/LCPO (arXiv:2503.04697) are *training* methods — their numbers do not transfer to prompting.
- **Intrinsic self-correction degrades reasoning without external feedback.** Huang et al., ICLR 2024 (arXiv:2310.01798): "rethink your answer" makes models flip correct answers to wrong. Reflection helps only when it injects *new information* — after being told it was wrong, even Llama-2-7B went 0.297→0.427 (arXiv:2405.06682), but the gain shrinks with model size. Prompt shape: never bare "reflect"; always "after two failures, re-read the code / run the failing test".
- **The interface description beats workflow prose.** SWE-agent ACI ablations (arXiv:2405.15793) — see §2.1 for the table. One worked demonstration of correct tool-call formatting is worth ~1.7pp (18.0→16.3 when removed).
- **NanoHarness** (arXiv:2609.32459, Sep 2026; all open-weight Qwen/DeepSeek): task-specific subagents +5.9pp, native tool registry +3.5-4.6pp, planning/todo tool "small gains", **context compression −3.9 to −4.9pp**, general-purpose subagents negative. Harness gains *shrink* as model capability grows. Its probing analysis quantifies our failure mode: unregularized agents over-probe (133 probes → fixed at 43) or under-probe (3 → 45). A prompt-level probing budget is the direct remedy.
- **SWE-Effi** (arXiv:2509.09853): re-reading the same files and redundant failed retries are the largest wasted-token categories across SWE-bench agents; long contexts degrade attention so the agent "forgets" observations.
- **Keep answer-format constraints loose and late.** "Let Me Speak Freely?" (arXiv:2408.02442, EMNLP 2024): JSON-schema-constrained outputs cost ~10-15% accuracy on math/symbolic reasoning — **disputed** by the rebuttal (arXiv:2411.16808). Safe synthesis: reason freely, format at the end.
- **Todo-anchored workflow.** Verdent's SWE-bench Verified 76.1% report credits "anchoring decisions to a clear todo list … reduces wasted tokens" (marketing-adjacent, but directionally consistent with NanoHarness's planning gains). Kimi K2.5's production system prompts "emphasize deep and proactive tool use … reason carefully, leverage tools, verify uncertain information" (arXiv:2602.02276) — the probe-hard → verify → answer formula.

### 1.2 Plausible but weak

- Explicit call budgets in the prompt (our "edit by call 12"): no paper ablates prompt-level call caps; harness-level evidence only.
- Gemma 4 docs' "LOW thinking" instruction: ~20% fewer thinking tokens, explicitly labeled a proof of concept.
- ACE / evolving playbooks (arXiv:2510.04618): +10.6 SWE-bench Verified, largest for smaller models — but it is a multi-task system, not a one-shot prompt. Transferable claim: **itemized, experience-shaped rules beat prose principles.**
- One worked example in the prompt (mini-swe-agent ships one): weak alone, but uniquely aimed at our escape-copying failure.

### 1.3 Myths / contradicted

- **"Budget forcing = a prompting trick."** s1 suppresses the end-of-thinking token *during decoding* and its model was fine-tuned. "Wait, check again" prompting is not budget forcing, and follow-ups show it often doesn't improve performance (ICLR 2026 blog track; arXiv:2610.27190).
- **"Ask the model to reflect and it improves."** Contradicted without external feedback (Huang et al.).
- **"More workflow prose helps small models."** Open-weight production prompts do carry long add-ons (see docs/prompt-research.md), but NanoHarness shows weak models exploit complex harnesses poorly and padded context is negative. Signal: *few, concrete, failure-shaped rules* > long workflows.
- **"Strict structured thinking improves reliability."** Disputed at best (above). Related real cost: Qwen3-Coder-Next moved to XML tool calls because "JSON introduces heavy escaping overhead for multi-line code" (arXiv:2603.00729) — training-time acknowledgment of the exact axis our harness's double-escaping sits on.

### 1.4 Gemma 4 specifics

- Gemma 4 has a **native `system` role, native tool-call tokens, and a thinking channel** (official prompt-formatting doc, ai.google.dev/gemma/docs/core/prompt-formatting-gemma4): `<|turn>system` blocks are a trained concept (unlike Gemma 3 — the "Gemma ignores system prompts" lore predates Gemma 4). Tool calls use `<|tool_call>` with `<|"|>` string delimiters designed to keep braces/commas literal.
- Doc warnings that read like our failure modes: (i) Gemma 4 was **not trained with raw prior thoughts re-injected** into the prompt outside tool-call turns — re-injecting risks "cyclical reasoning in long-running agents"; summarize instead. (ii) Larger Gemma 4 models may emit an empty thought channel even with thinking off; an empty `<|channel>thought<channel|>` block stabilizes them.
- **Official sampling for 31B: temperature 1.0, top_p 0.95, top_k 64** — our config already matches the model card. (Our k3 found temp 0.2 ≈ noise vs 1.0; the public 0.18/0.24 configs' 0.2 has no external support for Gemma 4.)
- Agentic positioning: model card Tau2 benchmark 24.5% (E2B) → 76.9% (31B). The 31B is the model meant for agent workflows; our E2B/E4B local plateau matches.
- No published SWE-bench-agentic number exists for any Gemma model; the Kaggle competition is effectively the only public Gemma 4 agent benchmark.

## 2. Tool and interface design

### 2.1 SWE-agent ACI ablations (Yang et al., NeurIPS 2024; arXiv:2405.15793; GPT-4 Turbo, SWE-bench Lite, full config 18.0%)

| Interface variable | Variant | Score | Delta |
|---|---|---|---|
| File viewer window | 30 lines | 14.3% | −3.7 |
| | **100 lines** | **18.0%** | best |
| | full file | 12.7% | −5.3 |
| Edit | no edit tool (bash/sed) | 10.3% | −7.7 |
| | edit without lint guard | 15.0% | −3.0 |
| | **edit + lint guard (reject+revert on syntax errors)** | **18.0%** | best |
| Search | none | 15.7% | −2.3 |
| | iterative/interactive browse | 12.0% | −6.0 |
| | **summarized one-shot results** | **18.0%** | best |
| History | full history | 15.0% | −3.0 |
| | last-5 observations | 18.0% | best |
| Prompt | remove worked demonstration | 16.3% | −1.7 |

- Pre-retrieval RAG baseline: **1.31% (full) / 2.67% (Lite)** vs 18.0% agentic — the interface carries the agent, not the retrieval index.
- **Edit retry statistics** (all trajectories): 51.7% contain ≥1 failed edit; a fresh edit succeeds 90.5% of the time but only **57.2% after one failed edit**. The failed-match → retry loop is the highest-leverage place for instructions.
- Same ACI on Claude 3 Opus: 13.0% Lite — interface gains transfer across models.

### 2.2 Edit formats (Aider)

- **Weak models: whole-file is the most reliable format** (GPT-3.5: whole 39-46% vs search/replace ~19-30%) — but our `read_file` caps at 150 lines, so whole-file rewrites via `write_file` are structurally unsafe in our harness regardless.
- **Frontier-model laziness:** GPT-4 Turbo SEARCH/REPLACE 20% with elisions on 12/89 tasks; udiff 61% with elisions on 4/89. Format choice trades reliability against cost; the weaker the model, the more guardrails it needs around search/replace.
- **Aider's harness-side retry engineering matters more than the prompt:** removing its flexible patching (hunk normalization, missing-`+` detection, whitespace tolerance) increased edit errors **9×**; removing high-level-diff prompting +30-50%. We have none of that machinery — our prompt must do the work.
- Gemini models "often fail to conform to the fencing approach" — format non-conformance is a known model-family failure, handled by changing the contract, not the model.

### 2.3 Tool descriptions and tool count

- **Anthropic, "Writing effective tools for agents"** (2025-09-11): few, consolidated tools ("too many or overlapping tools distract agents and increase mistakes"); descriptions as onboarding for a new teammate ("small description refinements … dramatically reducing error rates" on SWE-bench Verified); error/truncation messages must **steer the next action**; a CONCISE/DETAILED enum cut a tool response 206→72 tokens; semantic identifiers beat opaque ones.
- **OpenAI function-calling guide:** <20 tools; enums to prevent invalid states; "pass the intern test"; **parameter descriptions should encode recurring failure modes** (mine your logs); examples in descriptions may hurt reasoning models; use the system prompt to say when *not* to call each tool.
- **MCP smells study** (arXiv:2602.14878; 856 tools, 4 models): 97.1% of real descriptions have defects (unstated limitations 89.8%, missing usage guidelines 89.3%). Fixing descriptions: task success **+5.85pp median** but execution steps **+67%** — buy accuracy selectively. Examples never statistically required; "purpose + guidelines" was often the best compact subset.
- **GPT-4.1 prompting guide:** the three agentic reminders (persistence, tool-calling, planning) ≈ **+20%** on SWE-bench Verified; explicit planning alone +4%; API-parsed schemas vs schemas pasted into the prompt +2%.
- τ-bench (arXiv:2406.12045): even GPT-4o-class agents succeed on <50% of τ-tasks; high run-to-run inconsistency — budget discipline beats cleverness.

### 2.4 Output formatting and escaping

- **Natural Language Tools** (arXiv:2510.14453; 10 models, 6,400 trials): replacing JSON tool calling with natural language raised accuracy **69.1% → 87.5% (+18.4pp)**, variance −70%, tokens −31.4%. Open-weight models gained most (+26.1pp avg; Kimi +50pp, Llama-4-Scout +34pp). Mechanisms: format burden, task interference, training misalignment.
- Our harness's **double-JSON-escaped tool results** are the extreme case of exactly this. We cannot fix the serialization (it is the scorer's code path), but we can prompt: displayed code contains literal escapes that are NOT in the file; never copy an escaped substring into edit arguments; prefer edit boundaries on lines without quotes.
- Anthropic: structure choice (XML/JSON/Markdown) has no universal winner — "test with your own evaluations". Claude Code caps tool responses at 25k tokens.

## 3. Fewer calls, smaller context

### 3.1 Compression: condensers, masking, pruning

- **OpenHands condenser** (openhands.dev blog, 2025-04-09): threshold-triggered summarization of older interactions; SWE-bench Verified subset **54% vs 53%** (condensed vs baseline) at **less than half** the settled per-turn cost. Honest claim: same solve rate, half cost.
- **"The Complexity Trap"** (arXiv:2508.21433, NeurIPS 2025 DL4C): **observations are ~84% of trajectory tokens**; observation masking (placeholder for observations older than a rolling M=10 window, keep all reasoning/actions) matches LLM summarization while halving cost. Solve rates barely move (Qwen3-32B-thinking 23.0 raw / 24.6 masked / 24.8 summarized). M=20 degraded; masking needs ~10 warm-up turns.
- **SWE-Pruner** (arXiv:2601.16746, Jan 2026): 0.6B neural skimmer over old context, **23-54% token reduction while even improving success**.
- Takeaway: drop/mask old *tool outputs*, never old reasoning/decisions; summaries must carry "goals, progress, what's left, which files/tests matter".

### 3.2 Sub-agents

- **Anthropic multi-agent research system** (2025-06-13): agents use ~4× chat tokens, multi-agent ~15×; +90.2% over single-agent Opus 4 on their research eval — but coding "has fewer parallelizable subtasks"; token spend alone explains 80% of BrowseComp variance.
- **Anthropic context engineering**: sub-agents burn tens of thousands of tokens in a clean window and return ~1,000-2,000-token summaries; Claude Code sub-agents start fresh (don't inherit parent knowledge — brief them or pay re-exploration).
- **Cognition, "Don't Build Multi-Agents"**: share full context; actions carry implicit decisions; the allowed use of sub-agents is **read-only context gathering**, never acting.
- **For small models: no published ablation.** Our sub-agent would be the same 31B with the same defects; `skip_summarization: true` (starter-kit style) avoids summarization loss but returns the raw noise. NanoHarness: task-specific +5.9pp, general-purpose negative. Hold unless traces show main-context drowning.

### 3.3 Loop/repeat detection

- OpenHands **Stuck Detector** (docs.openhands.dev / SDK source): detects identical action-observation pairs, repeated errors, alternating pairs — and injects a warning or stops. **Production scaffolds do not trust the model to notice its own loops.** We can't modify swegemma; the prompt surrogate is the standing rules in TL;DR #2/#6 plus SWE-agent's stat: after one failed edit, success drops 90.5%→57.2%, so "after two failed attempts at the same approach, switch approach".

### 3.4 Search-first navigation

- ACI ablations above (summarized search 18.0% vs browse 12.0% vs RAG 1.31-2.67%).
- **Augment Code's SWE-bench Verified #1** (jxnl.co writeup, Sep 2025): "grep and find were sufficient" — embedding retrieval wasn't the bottleneck; code has distinctive searchable keywords; persistence with simple tools compensates for weak retrieval.
- Aider repo map (tree-sitter symbol graph ranked by centrality, ~1k token budget): the "one compact map beats many reads" idea; no benchmark numbers on that page. [W]
- Our graph tools (`search_similar_code` etc.): no published head-to-head vs grep in SWE-bench agents; the forum overflow incident is fixed in swegemma 0.2.11 (5,000-char cap) — if re-enabled, scope to a fallback after grep fails, never the first move.

### 3.5 KV-cache hygiene and compaction survival

- **Manus context-engineering blog** (2025-07-18): KV-cache hit rate is "the single most important metric" for a production agent. Rules: **append-only context**, stable serialization, immutable system prompt and tool definitions, **mask tools rather than remove them**, no timestamps in the prompt.
- **vLLM automatic prefix caching** (docs.vllm.ai): on by default in vLLM V1; multi-turn conversation is the beneficiary case; prefill only. The scorer's launcher mirrors ours, so per-task model calls mostly hit cache *if the prefix is stable*.
- **Anthropic prompt caching**: a change at any level invalidates that level and everything after it.
- Mid-task **compaction at 14,336 tokens rewrites the middle of history** — one re-prefill, and early findings can be lost. What preserves findings (from Claude Code's compaction design and Anthropic's note-taking pattern): keep decisions/unresolved bugs/implementation details in the summary; re-add recently accessed files; persist notes outside the window. Our prompt surrogate: "after any context summary, re-verify the current diff (`git diff`) and re-read only the file you were editing" — plus the structural fix: keep main context under the threshold so compaction never fires.
- Phil Schmid's context-engineering part 2 [W]: sub-agents sharing a mutable prefix with the parent pay a KV-cache penalty.

### 3.6 Parallel tool calls

- **VibeKanban, "Scoring 71% on SWE-bench Verified in half the steps"**: Sonnet 4, <19 steps/task avg vs >40 for comparable agents. The decisive trick: the model does **not** reliably emit parallel calls from a one-shot system-prompt instruction — they inject "EFFICIENCY TIP: … consider running multiple related commands in one response" after *every* single-call step. Removing custom tools (debugger MCP, critic agents) changed nothing; print debugging sufficed.
- Small models frequently fail to emit multi-calls in correct format (vLLM tool-calling docs); no BFCL small-model parallel numbers published. [W] for 31B — A/B on dev24, watch for malformed multi-calls.
- For us the win is turn count and thinking tokens (generation ≈ 70% of agent time in k1), not GPU throughput: N reads in 1 turn ≈ N−1 fewer thinking+prefill cycles.

### 3.7 Budgets and stopping

- **mini-SWE-agent**: bash-only, ~100-step budget, 65% (Sonnet 4) → >74% (Gemini 3 Pro) Verified. **mini-roulette** (swebench.com, 2025-08-20): gains become marginal ~50 steps; cost keeps rising.
- **SWE-agent v1.0** replaced step budgets with cost budgets because step counts vary up to 5× across model families. Qwen3-32B-thinking trajectories: ~15 median turns vs ~30 for frontier (Complexity Trap appendix) — small models finish (or die) earlier; steps are usually not the binding budget, *time* is.
- VibeKanban's failure analysis: most unsolved tasks were **ambiguous**, not budget-exhausted. Stopping design that works: an explicit cheap submit action (ours: `submit_patch`, free) rather than the model declaring "done" in prose.

## 4. What small models on SWE-bench actually score (case studies)

| Model (size) | Scaffold | Resolved | Source |
|---|---|---|---|
| Qwen2.5-Coder-32B-Instruct | mini-SWE-agent (bash-only, prompting-only) | **9.0%** | swebench.com [M] |
| Qwen3-32B (non-coder) | mini-SWE-agent | **15.2%** | SambaNova blog [S] |
| Qwen3-Coder-30B-A3B | single-shot long-context (BM25+oracle localization) | **7%** | SambaNova [S] |
| OpenHands-LM-32B (fine-tuned) | OpenHands CodeAct | **37.2%** | openhands.dev [S] |
| SWE-agent-LM-32B (SWE-smith data) | OpenHands | **40.2%** | SWE-bench/SWE-smith [M] |
| DeepSWE-Preview (RL on Qwen3-32B) | R2E-Gym, 64k ctx, 100 steps | **42.2%** pass@1 | Together [M] |
| Devstral Small 24B | OpenHands | **46.8% → 53.6%** | Mistral [M] |
| Qwen3-Coder-30B-A3B | OpenHands, 100 turns | **51.6%** self-reported | HF discussion [M] |
| OpenThinker-Agent-8B | Terminus-2 + interleaved thinking, temp 1.0 | **54.0%** vs 41.9% baseline | arXiv:2606.24855 [M] |

- **The pattern: every ≤32B model above ~37% is *trained*; the same-class bases with prompting-only scaffolds sit at 9-15%.** "Agentic scaffolding is essential" (SambaNova), and failed episodes run ~2× longer contexts than passed ones (DeepSeek-R1 ~15.5k vs ~8.5k tokens) — context length is a *symptom* of being lost, matching our re-reading traces.
- **Staged localization helps small models most:** giving CodeScout-14B localization output lifted Qwen3-4B 13.40%→17.20% (+3.8pp) but Qwen3-Coder-30B only +0.8pp (Modal blog) — at 31B, external localization tools have small marginal value; cheap prompt rules are the right size.
- **"Dissecting the SWE-Bench Leaderboards"** (arXiv:2506.17208): model choice ≥ scaffold class for frontier models; small-model scaffolds that add value: repo-graph localization (Nemotron-CORTEXA), vote-based patch selection (Agentless Mini), reward-model patch picking (AgentScope), critic-based trajectory selection (Nebius).
- **Interleaved thinking** (reasoning between tool calls): vLLM serves it with tool+reasoning parsers; the documented pattern appends reasoning back into the next request (docs.vllm.ai/en/latest/features/interleaved_thinking) — with the caveat it "increases token usage and response latency". Google's own Gemma 4 function-calling docs: `enable_thinking=True` "boosts accuracy". Terminus-2/OpenThinker evaluate at temp 1.0 with interleaved thinking. NVIDIA's SWE-RL recipe for Qwen3-30B-A3B-Thinking preserves thinking across tool turns via a custom chat template. Known breakage mode: templates that drop/dangling `<think>` spans across tool turns degrade multi-step agents. Our equivalent: `thinking_budget` + `include_thoughts` on every turn, plus a prompt rule demanding a short reasoning statement before each call.
- **Best-of-N**: DeepSWE 42.2% pass@1 → 57.9% Best@8 → 59.0% Best@16 — explicitly an **oracle upper bound** ("if an ideal verifier could pick"), not deployable, and k rollouts cost k× the budget. Deployable selectors need a trained critic or reward model. The n=1 residue that works in our harness: Agentless-style self-validation (generate and run a repro/regression check before submitting) — costs 1-2 calls.
- **Quantization (W4A16/QAT)**: large PTQ study (arXiv:2411.02355): ~99.4% average 4-bit recovery of bf16, coding (HumanEval+) 98.9%; IFEval among the weakest; small models and hard reasoning degrade most; GPTQ > AWQ on coding. **No published W4A16-vs-bf16 agentic/tool-use eval exists.** Agent-model warning: openhands-lm-32b card — "somewhat sensitive to quantization". Google's QAT checkpoints "preserve similar quality as half precision" (developers.googleblog.com) — QAT is the safer-than-PTQ case.
- **LoRA on quantized base**: LoRA-Inlaid/LoRA-Increment (NeurIPS 2024): naively loading an fp16 LoRA onto a quantized base loses accuracy; joint quantization of base+adapter is the fix. Our plan (train on bf16, serve on QAT-W4A16) sits between the two — plausible because QAT's weight gap is small, but adapter-side training on QAT logits would be the evidence-aligned choice.
- **mini-SWE-agent design** (github.com/SWE-bench/mini-swe-agent, config/default.yaml): system prompt requires a **THOUGHT section before every command** and "exactly ONE bash command"; six-step workflow (read code → repro script → fix → verify → edge cases → submit); embedded sed/nl/heredoc examples; `PAGER=cat` env hygiene; output >10k chars truncated to 5k head + 5k tail with a "run a more selective command" warning. Its minimalism **does not transfer to models that weren't agent-trained** (9.0% from Qwen2.5-Coder-32B vs 65-74% from frontier models).

## 5. Mapped to our failure modes

| Our measured problem (k1/k2) | External evidence | Change |
|---|---|---|
| 130/337 read_file calls re-read lines; 132 read <50 lines | ACI window ablation (30-line 14.3 / 100-line 18.0 / full 12.7); SWE-Effi (re-reading = largest waste); Complexity Trap (observations = 84% of tokens) | Keep "read ~150 lines"; hard rule: never read a range you already hold — cite it from memory; grep -n to locate, then one targeted read; probe cap (~6 reads before first edit) |
| Escape-copying into `edit_file` old_string; edit failures | NLT (+18.4pp from format burden); Qwen3-Coder-Next moved off JSON for escaping; Aider 9× flexible-patching; ACI 57.2%-after-failure | Explicit escape rules + one worked edit example copied correctly from tool output; on failed match: re-read that range once, retype — never hand-patch the old string |
| Repro scripts rewritten up to 10×; tasks end with no edit | Huang et al. (reflection needs external evidence); NanoHarness probing budget | Write repro once, edit it; after two failed runs the next call must be a read or an edit, not another script |
| First edit at median call 12; 9/40 empty patches | GPT-4.1 reminders (+20%); Verdent todo-anchoring; mini-swe-agent six-step workflow; Agentless self-validation | Keep call plan; add "never end without a non-empty patch; a partial root-cause fix beats no fix"; run repro/targeted tests before submit_patch |
| 15/40 tasks exhaust 28 calls; time almost never binds | mini-roulette (~50-step plateau); Qwen3-32B ~15-turn medians; SWE-agent 5× step variance | A/B `max_tool_calls` 40 at 6 min on dev24; keep time at 6 |
| Long edit_file calls truncated at max_output_tokens | mini-swe-agent one-action rule; our own truncation incidents | Small incremental edits; one action per call |
| Compaction can drop early findings | Claude Code compaction design; Manus append-only; note-taking pattern | Cache hygiene: byte-stable prompt/tool list, nothing dynamic; prompt line: after any context summary, re-verify `git diff` and re-read only the file being edited |
| Context drowning (hypothesis, unverified) | Anthropic sub-agent pattern [S] but general-purpose subagents negative in NanoHarness; same-model sub-agent [W] | Hold; A/B only if traces show the main agent drowning in file content |

## 6. Contradictions and open questions

- **Temperature:** public competition configs use 0.2; the Gemma 4 model card says 1.0/top_p 0.95/top_k 64; our k3 found 0.2 ≈ noise. Model card + our data agree — keep 1.0. If ever re-tested, Qwen's externally evidenced point for thinking models is 0.6, not 0.2.
- **Whole-file edits:** Aider found whole-file most reliable for *weak* models, but with our 150-line read cap whole-file rewrites are structurally unsafe. Not a contradiction — a harness difference.
- **Context compression:** NanoHarness found −3.9 to −4.9pp; OpenHands found −1pp at half cost. Different mechanisms (padded process text vs masking old observations). We don't control the harness's compaction anyway; the prompt-side surrogate is keeping context small and findings restated.
- **Graph tools:** embedding-first navigation collapsed in the ACI paper (1.31-2.67%), but that was pre-retrieval *instead of* agentic search; our graph tools as a *fallback* after grep are untested. Cheap A/B at best.
- **Interleaved thinking on Gemma 4 via prompting:** Google's docs say thinking before tool calls boosts accuracy, but there is no published ablation isolating a "THOUGHT before every call" *prompt rule* (as opposed to the trained/template behaviour). Best proxy is mini-swe-agent's format plus Terminus-2's recipe.
- **Could not verify (Kaggle JS-blocked):** forum topics, the 0.18/0.24 notebooks' current content, dmitriigluzdov's datasets. Everything competition-specific here rests on our own AGENTS.md records.

## 7. Key sources

- SWE-agent ACI: arXiv:2405.15793 (Yang et al., NeurIPS 2024); swe-agent.com/0.7/background
- Natural Language Tools: arXiv:2510.14453
- Complexity Trap (observation masking): arXiv:2508.21433
- SWE-Effi: arXiv:2509.09853; SWE-Pruner: arXiv:2601.16746
- NanoHarness: arXiv:2609.32459
- Chain of Draft: arXiv:2502.00934; Sketch-of-Thought: arXiv:2503.01141; CoD-on-code: arXiv:2506.10987; TALE: arXiv:2412.18547
- Self-correction: arXiv:2310.01798 (Huang et al., ICLR 2024); arXiv:2405.06682
- Structured output: arXiv:2408.02442 and rebuttal arXiv:2411.16808; Qwen3-Coder-Next: arXiv:2603.00729
- Budget forcing: arXiv:2501.19393 (s1); arXiv:2503.04697 (L1); ICLR 2026 follow-up; arXiv:2610.27190
- Aider: aider.chat/docs/benchmarks.html, /docs/unified-diffs.html
- Anthropic: anthropic.com/engineering/writing-tools-for-agents; /effective-context-engineering-for-ai-agents; /multi-agent-research-system; platform.claude.com prompt-caching docs
- OpenAI: developers.openai.com function-calling guide; GPT-4.1 prompting guide (cookbook)
- MCP smells: arXiv:2602.14878; τ-bench: arXiv:2406.12045
- Manus: manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus
- Cognition: cognition.com/blog/dont-build-multi-agents
- OpenHands condenser: openhands.dev blog 2025-04-09; Stuck detector: docs.openhands.dev
- VibeKanban: vibekanban.com/blog/scoring-71-on-swe-bench-verified-in-half-the-steps
- mini-SWE-agent: github.com/SWE-bench/mini-swe-agent; swebench.com mini-roulette post
- Small-model case studies: openhands.dev openhands-lm-32b blog; together.ai/blog/deepswe; mistral.ai/news/devstral; arXiv:2506.17208 (leaderboard dissection); Modal blog; arXiv:2606.24855 (OpenThinker-Agent); docs.nvidia.com/nemo/rl SWE-RL guide
- Quantization: arXiv:2411.02355; LoRA-Inlaid (NeurIPS 2024 proceedings); developers.googleblog.com Gemma 3 QAT
- Gemma 4: ai.google.dev/gemma/docs/core/prompt-formatting-gemma4; /capabilities/text/function-calling-gemma4; model card
- vLLM: docs.vllm.ai automatic_prefix_caching; /en/latest/features/interleaved_thinking; /en/latest/features/tool_calling
