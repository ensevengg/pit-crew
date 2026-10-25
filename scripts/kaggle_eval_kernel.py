"""Kaggle kernel: run a submission on public tasks on 4x L4, the way the getting-started notebook does.

This is a template. scripts/kaggle_push.py fills in the constants below and pushes it.
Outputs in /kaggle/working/results: task_results.jsonl, patches/, traces/, logs/, timing.jsonl,
run.json. The notebook's subprocess sandbox lacks test dependencies, so its `resolved` is not
trusted: grade the patches locally with scripts/grade_patches.py.
"""

import asyncio
import glob
import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

SUBMISSION_FILES = __SUBMISSION_FILES__
TASK_IDS = __TASK_IDS__
BUDGET_HOURS = __BUDGET_HOURS__
RUN_NAME = __RUN_NAME__
# None, or {'rank': r, 'source': scripts/make_dummy_lora.py}: build a zero adapter named `dummy`
# from the model's own shapes (too big to embed here), to time LoRA serving.
DUMMY_LORA = __DUMMY_LORA__

T0 = time.time()

# --- Environment, as in the getting-started notebook --------------------------------------
os.environ['TRANSFORMERS_NO_TF'] = '1'
os.environ['TRANSFORMERS_NO_FLAX'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['VLLM_NO_USAGE_STATS'] = '1'
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
os.environ['VLLM_ENGINE_READY_TIMEOUT_S'] = '3600'  # the notebook uses 1200; see startup_timeout
os.environ['VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS'] = '1'
os.environ['NCCL_DEBUG'] = 'WARN'
os.environ['LITELLM_LOCAL_MODEL_COST_MAP'] = 'True'
os.environ['LITELLM_TELEMETRY'] = 'False'
os.environ['LITELLM_LOG'] = 'WARNING'
os.environ['OPENAI_API_KEY'] = os.environ.get('OPENAI_API_KEY', 'EMPTY')
os.environ['LOCAL_API_KEY'] = os.environ.get('LOCAL_API_KEY', 'EMPTY')
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OTEL_SDK_DISABLED'] = 'true'
os.environ['OTEL_PYTHON_DISABLED'] = 'true'


def log(msg: str) -> None:
    print(f'[{(time.time() - T0) / 60:6.1f} min] {msg}', flush=True)


def configure_logging() -> None:
    for name in ('LiteLLM', 'LiteLLM Router', 'LiteLLM Proxy', 'litellm', 'httpx', 'httpcore',
                 'openai', 'urllib3', 'opentelemetry', 'opentelemetry.context'):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        if 'litellm' in name.lower():
            lg.propagate = False
            lg.handlers.clear()


configure_logging()

WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
for pth in glob.glob('/usr/local/lib/python*/dist-packages/*cutlass*.pth') + glob.glob(
        '/usr/local/lib/python*/site-packages/*cutlass*.pth'):
    try:
        os.unlink(pth)
    except OSError:
        pass
tmp_whl = Path('/tmp/wheelhouse')
tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE_DIR.glob('*.whl'):
    if 'cutlass' in w.name.lower():
        continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp_whl / name).exists():
        try:
            os.symlink(w, tmp_whl / name)
        except OSError:
            shutil.copyfile(w, tmp_whl / name)
if not any(tmp_whl.glob('*.whl')):
    # A kernel whose first push hit Kaggle's 2-session limit ran every later version without
    # its datasets (k6, 2026-10-23); the same files under a new name ran normally.
    mounted = sorted(str(p) for p in Path('/kaggle/input').glob('*/*/*'))
    raise SystemExit(f'no wheels in {WHEELHOUSE_DIR}; /kaggle/input has {mounted}. '
                     'Push again with a new --name.')
log(f'installing {len(list(tmp_whl.glob("*.whl")))} wheelhouse wheels')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall',
                *sorted(str(w) for w in tmp_whl.glob('*.whl'))], check=True)
importlib.invalidate_caches()
configure_logging()

# --- Submission, tasks, wheels --------------------------------------------------------------
import litellm  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from adk_submission import VllmConfig, VllmServer, discover_adapters  # noqa: E402
from adk_submission.discovery import discover_declared_models  # noqa: E402
from google.adk.agents.context_cache_config import ContextCacheConfig  # noqa: E402
from google.adk.apps._configs import EventsCompactionConfig  # noqa: E402
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits  # noqa: E402
from swegemma.evaluate import Evaluator  # noqa: E402
from swegemma.models import load_tasks  # noqa: E402
from swegemma.results import append_task_result  # noqa: E402

litellm.drop_params = True
DATA_DIR = Path('/kaggle/input/competitions/gemma-4-developer-agent')
WORKING = Path('/kaggle/working')
RESULTS = WORKING / 'results'
AGENT_DIR = WORKING / 'submission'
RESULTS.mkdir(parents=True, exist_ok=True)
for rel, text in SUBMISSION_FILES.items():
    (AGENT_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
    (AGENT_DIR / rel).write_text(text, encoding='utf-8')


def find_wheels_dir() -> Path:
    """Our data/wheels-local (shipped wheels plus the missing test deps), uploaded as a private
    dataset; falls back to the competition's wheels."""
    for depth in ('*', '*/*', '*/*/*', '*/*/*/*'):
        hits = glob.glob(f'/kaggle/input/{depth}/dirty_equals-*.whl')
        if hits:
            return Path(hits[0]).parent
    return DATA_DIR / 'wheels'


WHEELS_DIR = find_wheels_dir()
raw = yaml.safe_load((AGENT_DIR / 'eval_config.yaml').read_text()) if (AGENT_DIR / 'eval_config.yaml').is_file() else {}
sec = (raw or {}).get('evaluation', raw or {})
turns = sec.get('max_turns', sec.get('max_llm_calls'))
budgets = {
    'timeout_seconds': int(sec.get('timeout_seconds', 300)),
    'verification_timeout_seconds': int(sec.get('verification_timeout_seconds', 300)),
    'max_tool_calls': int(sec.get('max_tool_calls', 100)),
    'max_time_minutes': float(sec.get('max_time_minutes', 60.0)),
    'max_turns': int(turns) if turns is not None else None,
}
run_info = {'name': RUN_NAME, 'budgets': budgets, 'task_ids': TASK_IDS, 'wheels_dir': str(WHEELS_DIR),
            'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            'python': sys.version.split()[0]}
(RESULTS / 'run.json').write_text(json.dumps(run_info, indent=2))
log(f'run {RUN_NAME}: {len(TASK_IDS)} tasks, budgets {budgets}, wheels {WHEELS_DIR}, gpus {run_info["gpus"]}')

# --- vLLM, as in the getting-started notebook ----------------------------------------------
declared = discover_declared_models(AGENT_DIR)
assert len(declared) == 1, f'expected exactly 1 declared model, got {sorted(declared)}'
model = next(iter(declared))
model_path = Path(f'/kaggle/input/models/google/gemma-4/other/{model}/2')
assert model_path.exists(), f'model weights not found at {model_path}'
if DUMMY_LORA:
    ns = {'__name__': 'make_dummy_lora'}
    exec(DUMMY_LORA['source'], ns)
    run_info['dummy_lora'] = ns['make_dummy_lora'](model_path, AGENT_DIR / 'adapters' / 'dummy', DUMMY_LORA['rank'])
    log(f'dummy LoRA: {run_info["dummy_lora"]}')
adapters = discover_adapters(str(AGENT_DIR), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
adapter_map = getattr(adapters, 'adapters', None) or {}
ranks = [r for info in adapter_map.values() if (r := getattr(info, 'rank', None)) is not None and r > 0]
gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 1


def prewarm(path: Path) -> None:
    """Read the weights once, in parallel, into the page cache, and time it.

    On 2026-10-22 vLLM sat at 'Loading safetensors checkpoint shards: 0/1' for 18 min reading
    the 31B weights from /kaggle/input and hit the 1,200 s startup limit (ServerStartupError).
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor
    files = [f for f in path.rglob('*') if f.is_file()]
    total = sum(f.stat().st_size for f in files)
    step = 256 << 20
    chunks = [(f, off, min(step, f.stat().st_size - off)) for f in files for off in range(0, f.stat().st_size, step)]
    done = [0]
    lock = threading.Lock()
    start = last = time.time()

    def read(chunk):
        nonlocal last
        f, off, n = chunk
        with open(f, 'rb', buffering=0) as fh:
            fh.seek(off)
            while n > 0:
                b = fh.read(min(16 << 20, n))
                if not b:
                    break
                n -= len(b)
                with lock:
                    done[0] += len(b)
                    if time.time() - last > 60:
                        last = time.time()
                        log(f'pre-read {done[0] / 1e9:.1f} of {total / 1e9:.1f} GB '
                            f'({done[0] / 1e6 / (last - start):.0f} MB/s)')

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(read, chunks))
    run_info['prewarm_s'] = round(time.time() - start, 1)
    run_info['weights_gb'] = round(total / 1e9, 2)
    log(f'pre-read {total / 1e9:.1f} GB of weights in {run_info["prewarm_s"]:.0f} s '
        f'({total / 1e6 / max(run_info["prewarm_s"], 0.1):.0f} MB/s)')


prewarm(model_path)
extra_args = {
    'gemma-4-12b-it-qat-w4a16-ct': (
        '--hf-overrides', '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}'),
}.get(model, ())
server = VllmServer(VllmConfig(
    model=str(model_path), port=8000, host='127.0.0.1',
    tool_call_parser='gemma4', reasoning_parser='gemma4', max_model_len=32768,
    dtype='bfloat16' if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else 'auto',
    gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
    enable_lora=bool(adapter_map), max_loras=max(1, len(adapter_map)),
    max_lora_rank=max(ranks) if ranks else 128, scheduler_reserve_full_isl=False,
    tensor_parallel_size=4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1),
    startup_timeout=60 * 60,  # the scorer allows 20 min; we want the real number, not a failure
    extra_args=extra_args,
), adapter_manifest=adapters)
t = time.time()
server.start()
run_info['vllm_startup_s'] = round(time.time() - t, 1)
(RESULTS / 'run.json').write_text(json.dumps(run_info, indent=2))
log(f'vLLM up for {model} in {run_info["vllm_startup_s"]} s')
models = server.create_model_registry(aliases=[model], model_prefix='openai/', api_key='EMPTY')

# --- Tasks, one at a time like the scorer ------------------------------------------------
limits, gen_constraints = build_submission_limits()
config = EvalConfig(
    tasks_path=DATA_DIR / 'tasks.jsonl',
    snapshots_dir=DATA_DIR / 'snapshots',
    results_dir=RESULTS,
    submission_dir=AGENT_DIR,
    models=models,
    sandbox='subprocess',
    **budgets,
    limits=limits,
    generation_constraints=gen_constraints,
    adapter_manifest=adapters,
    context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
    events_compaction_config=EventsCompactionConfig(
        compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5),
    graph_dir=str(DATA_DIR / 'graphs'),
    embeddings_dir=str(DATA_DIR / 'embeddings'),
    wheels_dir=WHEELS_DIR,
    verbose=False,
)


class TimedEvaluator(Evaluator):
    """Records Phase 1 time (sandbox setup + agent), the part the scorer's 12 h covers."""
    phase1: dict = {}

    async def _run_agent_sandbox(self, task, *args, **kwargs):
        start = time.perf_counter()
        try:
            return await super()._run_agent_sandbox(task, *args, **kwargs)
        finally:
            self.phase1[task.instance_id] = time.perf_counter() - start


evaluator = TimedEvaluator(config)
tasks = {t.instance_id: t for t in load_tasks(DATA_DIR / 'tasks.jsonl')}
done = []
for i, tid in enumerate(TASK_IDS, start=1):
    if time.time() - T0 > BUDGET_HOURS * 3600:
        log(f'time budget of {BUDGET_HOURS} h reached; stopping before {tid}')
        break
    start = time.perf_counter()
    row = {'instance_id': tid}
    try:
        res = asyncio.run(evaluator.evaluate_task(task=tasks[tid], task_index=i, total_tasks=len(TASK_IDS)))
        done.append(res)
        append_task_result(res, RESULTS, done)
        row.update(patch_chars=len(res.agent_patch or ''), tool_calls=res.tool_calls,
                   llm_calls=getattr(res, 'total_llm_calls', 0), kaggle_resolved=res.resolved,
                   error=(res.error or '')[:300] or None)
    except Exception:
        row['exception'] = traceback.format_exc()[-2000:]
    row['phase1_s'] = round(evaluator.phase1.get(tid, 0.0), 1)
    row['total_s'] = round(time.perf_counter() - start, 1)
    with open(RESULTS / 'timing.jsonl', 'a') as f:
        f.write(json.dumps(row) + '\n')
    log(f'[{i}/{len(TASK_IDS)}] {tid}: phase1 {row["phase1_s"]:.0f}s, tools {row.get("tool_calls")}, '
        f'patch {row.get("patch_chars")}, error {(row.get("error") or row.get("exception") or "")[:120]!r}')

run_info['tasks_done'] = len(done)
run_info['wall_min'] = round((time.time() - T0) / 60, 1)
(RESULTS / 'run.json').write_text(json.dumps(run_info, indent=2))
shutil.copytree(AGENT_DIR, RESULTS / 'submission', dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('*.safetensors'))
server.stop()
log(f'finished {len(done)}/{len(TASK_IDS)} tasks')
