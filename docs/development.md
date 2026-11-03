# 维护流程

[中文](development.md) · [English](development.en.md)

先同步远端，再分类问题：通用计算修回 Jittor，公共 Torch 行为修回 compat，DeepSpeed 私有接口才在本仓修改。运行时 version/source/rollback guards 不得放宽。

升级上游时从固定提交重新导出 `tests/`、`docs/_tutorials/`、LICENSE 和 README，逐字保留文件；更新 lock、runtime 私有源码 hash、pyproject 和 compatibility 清单。从固定文件路径再生成 catalog，验收场景填写具体 test_nodes。新增支持先运行官方测试和真实设备，再记录版本、硬件、节点与真实结果。各 ZeRO stage 在目标设备分别验收。

```bash
python tools/upstream_inventory.py --update-catalog
python tools/feature_inventory.py --update
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/support_matrix.py
python -m pytest -q
python -m build --no-isolation --outdir "$STATE/artifacts"
python tools/check_artifacts.py "$STATE/artifacts"
```

CI 执行 host 契约、元数据/生成文档校验与 wheel/sdist 审计。构建目录必须在仓库外且为空。

支持表先列单测，再列全部 DeepSpeedExamples 任务目录。公开 CLI 工具保留在教程导航和底层记录中。`tools/feature_inventory.py --update` 将新入口登记为未验证并保留证据；删除条目必须提供 `--review-removals` 原因。CI 校验发现清单完整性。

DeepSpeedExamples 的独立源码基线记录在 `upstream/examples-lock.json`，完整 Git 目录树离线校验并用于发现任务。升级时同步审查目录分组及中英文说明；每个可运行示例必须归入任务或明确的排除项。示例验收还需记录 `examples_commit`。

同步官方示例 checkout 后，更新示例基线：

```bash
python tools/examples_inventory.py --checkout "$EXAMPLES_CHECKOUT" --update
python tools/upstream_inventory.py --update-catalog
python tools/feature_inventory.py --update
python tools/support_matrix.py --update
```

任务按实施优先级排列：单测固定第一，其后以 `support/tasks.json` 的键顺序为准，同时用于支持页和验证页。新增任务须明确插入位置，依次考虑常用核心链路、主流扩展、分布式规模化、专项性能或小众集成，不按名称或验证状态自动排序。

支持表仅展示 NVIDIA / CUDA、AMD / ROCm、Ascend。CPU 用于内部回归和数值对拍，已有 CPU 证据保留在验证记录中；每个示例无需先通过 CPU 验收。CUDA 可直接与同一设备上的独立原生 PyTorch 对拍，ROCm、Ascend 同理；前向、相关参数与输入梯度、容差、实际设备放置及零 fallback 要求保持不变。
