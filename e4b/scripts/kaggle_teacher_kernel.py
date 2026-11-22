"""Kaggle kernel: generate teacher notes (e4b/train/teacher_prompt.md) with Gemma 4 31B on 4x L4.

Template: e4b/scripts/kaggle_teacher_push.py fills in the constants and pushes it. Prompts come either embedded
(gzip+base64, small trials) or from an attached dataset file (full runs). vLLM is started the way the eval
kernel does it (wheelhouse, pre-read, VllmServer); requests go out concurrently. Output, appended as it
arrives: /kaggle/working/teacher_out.jsonl ({instance_id, text, reasoning, usage, seconds}) and run.json.
"""
import base64, glob, gzip, importlib, json, os, shutil, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROMPTS_B64 = __PROMPTS_B64__          # None, or gzip+base64 of the prompts jsonl
PROMPTS_GLOB = __PROMPTS_GLOB__        # used when PROMPTS_B64 is None, e.g. '/kaggle/input/**/prompts.jsonl'
MODEL = __MODEL__
GEN = __GEN__                          # sampling: max_tokens, temperature, top_p, top_k, thinking_token_budget
CONCURRENCY = __CONCURRENCY__
BUDGET_HOURS = __BUDGET_HOURS__
T0 = time.time()

# Same env block as scripts/kaggle_eval_kernel.py. t2 left out VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS and
# vLLM ran out of memory warming up the sampler, so copy it whole rather than trimming.
for k, v in {'TRANSFORMERS_NO_TF': '1', 'TRANSFORMERS_NO_FLAX': '1', 'TRANSFORMERS_OFFLINE': '1',
             'VLLM_NO_USAGE_STATS': '1', 'VLLM_WORKER_MULTIPROC_METHOD': 'spawn',
             'VLLM_ENGINE_READY_TIMEOUT_S': '1200', 'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1',
             'NCCL_DEBUG': 'WARN', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True', 'LITELLM_TELEMETRY': 'False',
             'LITELLM_LOG': 'WARNING', 'OPENAI_API_KEY': 'EMPTY', 'LOCAL_API_KEY': 'EMPTY',
             'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'OTEL_SDK_DISABLED': 'true',
             'OTEL_PYTHON_DISABLED': 'true'}.items():
    os.environ[k] = v


def log(msg):
    print(f'[{(time.time() - T0) / 60:6.1f} min] {msg}', flush=True)


# --- Fail fast on the wrong machine (t1 got 2x T4 and died in vLLM's bf16 check) ---------------
_gpus = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                       capture_output=True, text=True).stdout.split('\n')
_gpus = [g.strip() for g in _gpus if g.strip()]
log(f'GPUs: {_gpus}')
if len(_gpus) != 4 or not all('L4' in g for g in _gpus):
    raise SystemExit(f'expected 4x L4, got {_gpus}: stopping before using quota')


# --- Wheelhouse (same as the eval kernel) ------------------------------------------------------
WHEELHOUSE_DIR = Path('/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse')
for pth in glob.glob('/usr/local/lib/python*/*-packages/*cutlass*.pth'):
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
        shutil.copyfile(w, tmp_whl / name)
if not any(tmp_whl.glob('*.whl')):
    raise SystemExit(f'no wheels in {WHEELHOUSE_DIR}; /kaggle/input has '
                     f'{sorted(str(p) for p in Path("/kaggle/input").glob("*/*/*"))}. Push again with a new --name.')
log(f'installing {len(list(tmp_whl.glob("*.whl")))} wheels')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall',
                *sorted(str(w) for w in tmp_whl.glob('*.whl'))], check=True)
importlib.invalidate_caches()

import torch  # noqa: E402
import urllib.request  # noqa: E402
from adk_submission import VllmConfig, VllmServer  # noqa: E402

WORKING = Path('/kaggle/working')
OUT = WORKING / 'teacher_out.jsonl'
run = {'model': MODEL, 'gen': GEN, 'concurrency': CONCURRENCY}

if PROMPTS_B64:
    rows = [json.loads(l) for l in gzip.decompress(base64.b64decode(PROMPTS_B64)).decode().splitlines() if l]
else:
    hits = glob.glob(PROMPTS_GLOB, recursive=True)
    assert hits, f'no prompts at {PROMPTS_GLOB}'
    rows = [json.loads(l) for l in open(hits[0]) if l.strip()]
log(f'{len(rows)} prompts')

model_path = Path(f'/kaggle/input/models/google/gemma-4/other/{MODEL}/2')
assert model_path.exists(), model_path


def prewarm(path):
    files = [f for f in path.rglob('*') if f.is_file()]
    step = 256 << 20
    chunks = [(f, o, min(step, f.stat().st_size - o)) for f in files for o in range(0, f.stat().st_size, step)]

    def read(c):
        f, off, n = c
        with open(f, 'rb', buffering=0) as fh:
            fh.seek(off)
            while n > 0:
                b = fh.read(min(16 << 20, n))
                if not b:
                    break
                n -= len(b)
    t = time.time()
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(read, chunks))
    run['prewarm_s'] = round(time.time() - t, 1)
    log(f'pre-read weights in {run["prewarm_s"]} s')


prewarm(model_path)
server = VllmServer(VllmConfig(
    model=str(model_path), port=8000, host='127.0.0.1', tool_call_parser='gemma4', reasoning_parser='gemma4',
    max_model_len=32768, dtype='bfloat16', gpu_memory_utilization=0.90, enable_auto_tool_choice=True,
    scheduler_reserve_full_isl=False, tensor_parallel_size=torch.cuda.device_count(),
    startup_timeout=1200,                                  # the scorer's limit; normal startup is ~5 min
    extra_args=['--max-num-seqs', str(max(64, CONCURRENCY))]))  # default 256; we never send more than this

# Watchdog: in t2 the engine core died but the API process lived on, so VllmServer waited out its whole
# timeout. Kill the server as soon as its log shows an engine failure; start() then raises at once.
FATAL = ('Engine core initialization failed', 'EngineCore failed', 'WorkerProc hit an exception',
         'CUDA out of memory')
watch = {'stop': False, 'hit': None}


def watchdog():
    """Runs for the whole job: during startup it kills the server on an engine failure (start() then
    raises at once); later it sets watch['hit'] so the workers stop instead of hanging or failing one by one."""
    while not watch['stop']:
        time.sleep(5)
        try:
            text = Path(server.log_path).read_text(errors='replace')
        except OSError:
            continue
        hit = next((f for f in FATAL if f in text), None)
        dead = server.process is not None and server.process.poll() is not None
        if hit or (dead and run.get('vllm_startup_s')):
            watch['hit'] = hit or 'vLLM process exited'
            log(f'watchdog: {watch["hit"]}, stopping')
            print(text[-6000:], flush=True)
            if server.process is not None and server.process.poll() is None:
                server.process.kill()
            return


threading.Thread(target=watchdog, daemon=True).start()
t = time.time()
try:
    server.start()
except Exception as e:
    log(f'vLLM failed to start ({watch["hit"] or type(e).__name__}): {str(e)[:2000]}')
    raise SystemExit(1)
run['vllm_startup_s'] = round(time.time() - t, 1)
log(f'vLLM up in {run["vllm_startup_s"]} s')

done = set()
if OUT.exists():
    for l in OUT.open():
        try:
            done.add(json.loads(l)['instance_id'])
        except (ValueError, KeyError):   # a line cut off by a killed session
            pass
todo = [r for r in rows if r['instance_id'] not in done]
lock = threading.Lock()
stats = {'n': 0, 'prompt_tokens': 0, 'completion_tokens': 0, 'errors': 0}
deadline = T0 + BUDGET_HOURS * 3600
t_gen = time.time()


def ask(r):
    try:
        _ask(r)
    except Exception as e:      # an odd response must not end the job before run.json is written
        with lock:
            stats['errors'] += 1
        log(f'{r["instance_id"]}: {type(e).__name__}: {e}')


def _ask(r):
    if time.time() > deadline or watch['hit']:
        return
    body = {'model': str(model_path), 'messages': [{'role': 'user', 'content': r['prompt']}],
            'max_tokens': GEN['max_tokens'], 'temperature': GEN['temperature'], 'top_p': GEN['top_p'],
            'top_k': GEN['top_k'], 'chat_template_kwargs': {'enable_thinking': True},
            'thinking_token_budget': GEN['thinking_token_budget']}
    t = time.time()
    for attempt in range(3):
        try:
            req = urllib.request.Request('http://127.0.0.1:8000/v1/chat/completions', json.dumps(body).encode(),
                                         {'Content-Type': 'application/json'})
            x = json.load(urllib.request.urlopen(req, timeout=1800))
            break
        except Exception as e:
            if attempt == 2 or watch['hit']:
                with lock:
                    stats['errors'] += 1
                log(f'{r["instance_id"]}: {e}')
                return
            time.sleep(5)
    m = x['choices'][0]['message']
    rec = {'instance_id': r['instance_id'], 'hash': r.get('hash'), 'text': m.get('content') or '',
           'reasoning': m.get('reasoning_content') or m.get('reasoning') or '', 'usage': x['usage'],
           'finish_reason': x['choices'][0].get('finish_reason'), 'seconds': round(time.time() - t, 1)}
    with lock:
        with OUT.open('a') as fh:
            fh.write(json.dumps(rec) + '\n')
        stats['n'] += 1
        stats['prompt_tokens'] += x['usage']['prompt_tokens']
        stats['completion_tokens'] += x['usage']['completion_tokens']
        if stats['n'] % 25 == 0:
            el = time.time() - t_gen
            log(f'{stats["n"]}/{len(todo)} done, {stats["completion_tokens"] / el:.0f} output tok/s, '
                f'{stats["prompt_tokens"] / el:.0f} prompt tok/s')


with ThreadPoolExecutor(CONCURRENCY) as ex:
    list(ex.map(ask, todo))
watch['stop'] = True
el = time.time() - t_gen
run.update(stats, todo=len(todo), stopped_by=watch['hit'] or ('budget' if time.time() > deadline else None),
           gen_seconds=round(el, 1), output_tok_s=round(stats['completion_tokens'] / max(el, 1), 1),
           total_minutes=round((time.time() - T0) / 60, 1))
(WORKING / 'run.json').write_text(json.dumps(run, indent=2))
log(f'done: {json.dumps(run)}')
server.stop() if hasattr(server, 'stop') else None
