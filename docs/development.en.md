# Testing and maintenance

[中文](development.md) · [Home](../README.en.md)

Host tests read public mechanisms from installed `jittor-compat` without initializing JIT. Alternatively set `JITTOR_COMPAT_SOURCE` explicitly to the matching `jittor/compat` directory; sibling main checkouts are never inferred.

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
python -m build --no-isolation --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

Run real tensor regressions in a separate process with an active Jittor Torch frontend:

```bash
python -m pytest --runtime -q
```

This command uses the frontend's configured device and does not automatically establish CUDA/NPU acceptance. Configure and record target-device identity and fallback counters separately. Host and runtime runs are separate; fake framework modules never enter runtime mode.

`tests/test_contract.py` contains hand-written controlled DeepSpeed fixtures, not copied official tests. `tests/test_runtime_norm.py` retains existing numerical regressions. Original code comes from the [pinned Jittor source](https://github.com/Jittor/jittor/tree/0a23c2410cf3571e15200466b4caf4019f90d8cf/adapters/jittor_adapters/deepspeed). Upstream code and tutorials refer to the [pinned DeepSpeed commit](https://github.com/deepspeedai/DeepSpeed/tree/f5af15c2b4da10411e340850c00ba0cb5b14fd87).

Reproduce before fixing and route changes to core, compat or library-private integration. Preserve version/source rejection, ownership-conflict and rollback negative tests. Wheels contain runtime code only; sdists retain tests, docs and support templates. Git maintains history.
