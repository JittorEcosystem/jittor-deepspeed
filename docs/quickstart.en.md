# Installation and execution

[中文](quickstart.md) · [English](quickstart.en.md)

Use a dedicated Python 3.11 environment from this checkout. CPU is the default and needs no GPU ordinal. Real training remains unverified; missing dependencies, compilation and device errors fail explicitly.

```bash
python -m pip install '.[upstream]'
export STATE="${STATE:-${XDG_CACHE_HOME:-$HOME/.cache}/jittor-deepspeed}"
mkdir -p "$STATE/tmp"
export TMPDIR="$STATE/tmp"
export JITTOR_HOME="$STATE/jittor"
python -m jittor.compat.shim.deploy --target "$STATE/shim"
export PYTHONPATH="$STATE/shim${PYTHONPATH:+:$PYTHONPATH}"
export JITTOR_TORCH_SHIM=1
export DS_ACCELERATOR=cpu
python examples/train.py --device cpu
```

The CPU accelerator may require upstream Intel Extension for PyTorch/oneCCL dependencies; installation failure is not support. For CUDA use `DS_ACCELERATOR=cuda` and `--device cuda` with your allocated `CUDA_VISIBLE_DEVICES`, without assuming an ordinal. Neither CPU nor CUDA training has been accepted here. See [tutorials](upstream-guide.en.md) and [tests](testing.en.md).
