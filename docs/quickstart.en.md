# Installation and usage

[中文](quickstart.md) · [Home](../README.en.md)

From this checkout, install in an isolated Python 3.11 environment:

```bash
python -m pip install '.[upstream]'
```

`jittor-compat` uses a pinned framework source commit; DeepSpeed is pinned to 0.19.7. Once the Jittor Torch frontend is active, `jittor.module_patches` discovers `jittor_deepspeed`. Activation must precede importing DeepSpeed; unknown versions or changed source hashes fail explicitly.

```python
import torch
import jittor
assert issubclass(torch.Tensor, jittor.Var)
from jittor_deepspeed import arm
arm()
import deepspeed
```

Continue with upstream `deepspeed.initialize`, Engine backward/step and checkpoint APIs. Frontend setup is documented in the [Jittor Torch shim guide](https://github.com/Jittor/jittor/blob/2.0-refactor/docs/compatibility/torch-shim.en.md). Use [official tutorials](https://www.deepspeed.ai/tutorials/) for training methodology; tutorial coverage is not an adapter support claim.

DeepCompile and elastic launch are unsupported. The private CPU shared-memory extension falls back to upstream public collectives. Complete model training has not been accepted in this standalone repository.
