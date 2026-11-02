"""Backend identity, source pin and synchronized runtime setup for real execution."""
import ast
from contextlib import ExitStack
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def runtime_inventory(directory):
    directory = Path(directory)
    result = {}
    for path in sorted(directory.rglob('*')):
        if path.is_symlink():
            raise ValueError('Runtime inventory rejects symbolic links')
        if '__pycache__' in path.relative_to(directory).parts:
            continue
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    if '__init__.py' not in result:
        raise ValueError('Runtime package is missing its initializer')
    return result


def verify_backend(torch, backend, jt=None):
    native = jt is not None and issubclass(torch.Tensor, jt.Var)
    if (backend == 'jittor') != native or (backend == 'torch' and hasattr(torch, '_torch_compat_install_context')):
        raise RuntimeError('Requested backend does not own torch.Tensor')


def prepare_output(path):
    path = Path(path).expanduser().resolve()
    if ROOT == path or ROOT in path.parents:
        raise ValueError('Runtime evidence and benchmarks must be outside the checkout')
    if path.exists():
        raise FileExistsError('Output already exists: ' + str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_record(path, record):
    with path.open('x') as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write('\n')


def pinned_sources():
    tree = ast.parse((ROOT / 'jittor_deepspeed/bootstrap.py').read_text())
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('UPSTREAM_COMMIT', 'SOURCE_SHA256'):
                constants[node.targets[0].id] = ast.literal_eval(node.value)
    return constants


def execution(backend, device, stack, record):
    accelerator = os.environ.get("DS_ACCELERATOR")
    if accelerator and accelerator != device:
        raise RuntimeError("DS_ACCELERATOR differs from requested device")
    os.environ["DS_ACCELERATOR"] = device
    import torch
    jt = None
    if backend == 'jittor':
        import jittor as jt
    else:
        jt = sys.modules.get('jittor')
    verify_backend(torch, backend, jt)
    if device == 'cuda':
        if getattr(torch.version, 'hip', None):
            raise RuntimeError('ROCm execution is not implemented by this CUDA runner')
        if backend == 'jittor' and jt.capability.accelerator('cuda').evidence.get('build_backend') != 'cuda':
            raise RuntimeError('Jittor CUDA runner requires a verified CUDA build')
    if backend == 'jittor':
        stack.enter_context(jt.runtime.scope(use_cuda=int(device == 'cuda'), backend_fallback='error'))
        record['fallback_before'] = int(jt.core.backend_fallback_count())
        import jittor_deepspeed
        record['adapter_runtime_sha256'] = runtime_inventory(Path(jittor_deepspeed.__file__).resolve().parent)
        jittor_deepspeed.arm()
    import deepspeed
    if metadata.version('deepspeed') != '0.19.7':
        raise RuntimeError('DeepSpeed installation is not 0.19.7')
    root = Path(deepspeed.__file__).resolve().parent
    pins = pinned_sources()
    for name, expected in pins['SOURCE_SHA256'].items():
        relative = 'compile/__init__.py' if name == 'deepspeed.compile' else name.removeprefix('deepspeed.').replace('.', '/') + '.py'
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError('Installed DeepSpeed source differs: ' + name)
    record.update(backend=backend, requested_device=device, upstream_commit=pins['UPSTREAM_COMMIT'],
                  versions={'torch_api': torch.__version__, 'deepspeed': metadata.version('deepspeed')},
                  python=sys.version, torch_file=torch.__file__, deepspeed_file=deepspeed.__file__,
                  cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                  placement_scope='Current process probe and fallback counters; subprocesses require independent device evidence.')
    if backend == 'jittor':
        record['versions'].update(jittor=jt.__version__, compat=metadata.version('jittor-compat'), integration=metadata.version('jittor-deepspeed'))
    probe = torch.ones(4, device=device).sum()
    if str(probe.device).split(':')[0] != device or probe.item() != 4:
        raise RuntimeError('Requested device failed real execution probe')
    record['probe_device'] = str(probe.device)
    record['hardware'] = torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'
    return torch, jt, deepspeed


def synchronize(torch, jt, backend, device):
    if backend == 'jittor':
        jt.sync_all()
    elif device == 'cuda':
        torch.cuda.synchronize()


def finish(torch, jt, backend, device, record):
    synchronize(torch, jt, backend, device)
    if backend == 'jittor':
        record['fallback_after'] = int(jt.core.backend_fallback_count())
        if record['fallback_after'] != record['fallback_before']:
            raise RuntimeError('Fallback count changed during measured execution')
