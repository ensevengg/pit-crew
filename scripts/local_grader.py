"""Local-only fixes that make the public tasks gradeable in our Docker sandbox.

Import this before running an Evaluator; `install()` wraps swegemma's
install_test_dependencies (used by both the agent container and the verification
container) with two fix-ups:

1. The repo's own package (rich, requests, httpx, fastapi) is shipped as a wheel and
   injected into site-packages, where it shadows the editable /workspace install.
   We delete it and reinstall /workspace in editable mode.
2. swegemma injects the newest wheel of every package. For each requirement the
   workspace declares (pyproject.toml, requirements*.txt) we install the newest
   shipped wheel that satisfies it instead, e.g. starlette<0.47 for older FastAPI.

None of this exists on the Kaggle scorer, which grades private repos whose
environments it has already validated. It only affects our local numbers.
"""

from __future__ import annotations

import logging
import re
import shlex
import tomllib
import zipfile
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from swegemma.harness import agent_runner, container_setup, verification
from swegemma import evaluate

logger = logging.getLogger('pit-crew.local_grader')

SP = '/usr/local/lib/python3.13/site-packages'
MARKER = f'{SP}/.pitcrew_fixed'
# repo -> the import package that the shipped wheel would shadow
OWN_PACKAGE = {
    'Textualize/rich': 'rich',
    'psf/requests': 'requests',
    'encode/httpx': 'httpx',
    'fastapi/fastapi': 'fastapi',
}

# test plugins swegemma deliberately never injects (skip_base_pkgs) but these repos' tests need
EXTRA_FOR_REPO = {
    'psf/requests': ['pytest-httpbin'],
}

_original = container_setup.install_test_dependencies


def _wheel_index(wheels_dir: Path) -> dict[str, dict[Version, Path]]:
    index: dict[str, dict[Version, Path]] = {}
    for w in wheels_dir.glob('*.whl'):
        if not container_setup._is_wheel_compatible_py313(w.name):
            continue
        name, ver = w.name.split('-')[:2]
        try:
            index.setdefault(canonicalize_name(name), {})[Version(ver)] = w
        except InvalidVersion:
            continue
    return index


def _top_level_names(wheel: Path) -> set[str]:
    """Top-level entries of a wheel (packages, modules, its .dist-info) plus any other
    installed .dist-info of the same project, as site-packages-relative glob patterns."""
    with zipfile.ZipFile(wheel) as zf:
        tops = {n.split('/', 1)[0] for n in zf.namelist()}
    tops = {t for t in tops if not t.endswith('.data')}
    dist = wheel.name.split('-')[0]
    tops.add(f'{dist}-*.dist-info')
    tops.add(f'{dist.lower()}-*.dist-info')
    return tops


def _declared_requirements(docker, cid: str) -> list[Requirement]:
    """Requirements from /workspace/pyproject.toml and requirements*.txt (following -r)."""
    lines: list[str] = []
    res = docker.exec(cid, 'cat /workspace/pyproject.toml 2>/dev/null')
    if res.exit_code == 0 and res.stdout.strip():
        try:
            data = tomllib.loads(res.stdout)
        except tomllib.TOMLDecodeError:
            data = {}
        project = data.get('project', {})
        lines += project.get('dependencies', [])
        for extra in project.get('optional-dependencies', {}).values():
            lines += extra
        for group in data.get('dependency-groups', {}).values():
            lines += [x for x in group if isinstance(x, str)]
    res = docker.exec(
        cid, 'cd /workspace && cat requirements*.txt requirements/*.txt 2>/dev/null'
    )
    lines += (res.stdout or '').splitlines()

    reqs = []
    for line in lines:
        line = line.split('#', 1)[0].strip()
        if not line or line.startswith('-'):
            continue
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        if req.marker is None or req.marker.evaluate({'python_version': '3.13'}):
            reqs.append(req)
    return reqs


def _installed_versions(docker, cid: str) -> dict[str, Version]:
    res = docker.exec(cid, f'ls -d {SP}/*.dist-info 2>/dev/null')
    out: dict[str, Version] = {}
    for path in (res.stdout or '').split():
        m = re.match(r'(.+)-([^-]+)\.dist-info$', Path(path).name)
        if m:
            try:
                out[canonicalize_name(m.group(1))] = Version(m.group(2))
            except InvalidVersion:
                pass
    return out


def _fix_container(docker, cid: str, repo: str, config) -> None:
    if docker.exec(cid, f'test -f {MARKER}').exit_code == 0:
        return
    wheels_dir = container_setup.resolve_wheels_dir(config)
    own = OWN_PACKAGE.get(repo)

    # 2. pin declared requirements to the newest shipped wheel that satisfies them
    if wheels_dir:
        index = _wheel_index(wheels_dir)
        installed = _installed_versions(docker, cid)
        specs: dict[str, list[Requirement]] = {}
        for req in _declared_requirements(docker, cid):
            specs.setdefault(canonicalize_name(req.name), []).append(req)
        to_install: list[Path] = []
        logger.info('%s %s: %d declared reqs, %d installed dists', repo, cid[:12],
                    len(specs), len(installed))
        for name, reqs in specs.items():
            if name == own or name not in index or name not in installed:
                continue
            ok = [v for v in index[name] if all(r.specifier.contains(v, prereleases=True) for r in reqs)]
            if ok and installed[name] not in ok:
                to_install.append(index[name][max(ok)])
        for name in EXTRA_FOR_REPO.get(repo, []):
            name = canonicalize_name(name)
            if name in index and name not in installed:
                to_install.append(index[name][max(index[name])])
        for w in to_install:
            docker.copy_to(cid, w, f'/tmp/{w.name}')
        if to_install:
            # The injected copies have no RECORD, so pip cannot uninstall them: delete by hand.
            stale = ' '.join(
                f'{SP}/{t}' for w in to_install for t in _top_level_names(w)
                if re.fullmatch(r'[\w.*-]+', t)  # unquoted so the dist-info globs expand
            )
            files = ' '.join(shlex.quote(f'/tmp/{w.name}') for w in to_install)
            res = docker.exec(
                cid,
                f'rm -rf {stale} && '
                f'pip install -q --no-index --no-deps --ignore-installed {files} && rm -f {files}',
            )
            logger.info('%s %s: pinned %s (exit %s) %s', repo, cid[:12], [w.name for w in to_install],
                        res.exit_code, (res.stderr or '')[-300:])

    # 1. drop the shipped copy of the repo's own package, then reinstall /workspace editable
    if own:
        docker.exec(
            cid,
            f'rm -rf {SP}/{own} {SP}/{own}-*.dist-info && '
            'pip install -q --no-index --find-links=/wheels --no-build-isolation --no-deps -e /workspace 2>/dev/null || true',
        )
    docker.exec(cid, f'touch {MARKER}')


def _wrapped(docker, container_id, repo='', *args, config=None, **kwargs):
    _original(docker, container_id, repo, *args, config=config, **kwargs)
    if type(docker).__name__ in {'SubprocessManager', 'SubprocessSandbox'}:
        return
    _fix_container(docker, container_id, repo, config)


def install(log_path: Path | None = None) -> None:
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path)
        handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    for mod in (container_setup, verification, agent_runner, evaluate):
        if hasattr(mod, 'install_test_dependencies'):
            mod.install_test_dependencies = _wrapped
