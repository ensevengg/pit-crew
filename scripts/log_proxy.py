"""Logging proxy between the harness and vLLM: records every request and response.

Used to capture exactly what adk_submission's litellm client sends (messages, tools,
reasoning fields), so training data can be rendered the same way.

    .venv/bin/python scripts/log_proxy.py --listen 8000 --upstream 8001 --out results/capture/<name>

Start vLLM on the upstream port (`./scripts/serve_local.sh <model> --port 8001`).
Each call is saved as <out>/<n>.json with keys request, response, status.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, web


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--listen', type=int, default=8000)
    ap.add_argument('--upstream', type=int, default=8001)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    counter = itertools.count(len(list(out.glob('*.json'))))
    upstream = f'http://127.0.0.1:{args.upstream}'

    async def handle(request: web.Request) -> web.StreamResponse:
        body = await request.read()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ('host', 'content-length')}
        async with ClientSession(timeout=ClientTimeout(total=None)) as s:
            async with s.request(request.method, upstream + request.path_qs, data=body, headers=headers) as r:
                data = await r.read()
                status = r.status
                ctype = r.headers.get('Content-Type', 'application/json')
        if request.path.endswith('/chat/completions') and body:
            rec = {'status': status, 'request': json.loads(body)}
            try:
                rec['response'] = json.loads(data)
            except ValueError:
                rec['response_raw'] = data.decode('utf-8', 'replace')
            (out / f'{next(counter):05d}.json').write_text(json.dumps(rec))
        return web.Response(body=data, status=status, content_type=ctype.split(';')[0])

    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_route('*', '/{tail:.*}', handle)
    web.run_app(app, host='127.0.0.1', port=args.listen, print=None)


if __name__ == '__main__':
    main()
