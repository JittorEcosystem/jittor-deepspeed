# 安装与运行

[中文](quickstart.md) · [English](quickstart.en.md)

使用独立 Python 3.11 环境，在本仓根目录执行。默认 CPU，不需要 GPU 编号；真实训练仍待验收，缺失依赖、编译失败与设备错误均直接报错。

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

CPU accelerator 可能需要 Intel Extension for PyTorch/oneCCL 等上游依赖；安装失败不能算支持。CUDA 改用 `DS_ACCELERATOR=cuda` 与 `--device cuda`，自行设置分配到的 `CUDA_VISIBLE_DEVICES`，不要照抄固定卡号。CPU、CUDA 都尚未完成此仓真实训练验收。官方教程见[导航](upstream-guide.md)，官方测试见[测试](testing.md)。
