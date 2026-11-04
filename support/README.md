# 支持范围记录

[中文](README.md) · [English](README.en.md)

`scope.json` 记录能力分组、官方 catalog_refs、精确 test_nodes 和四类芯片状态。`results.json` 区分受控 host 基线与真实 runtime_runs。`case.template.json` 是新增场景的字段模板，复制到 scope.cases 后填写官方来源。`upstream-suites.json` 定义官方测试选择集。

将仓库外 runner 的真实证据审核后收录到 results.runtime_runs，以稳定 run_id 引用；场景填写实际 nodeid、hardware 列表与对应 run_id，再运行生成器。校验会拒绝 host 证据、设备/硬件/提交不匹配、未执行/skip/xfail/failure。场景按实际范围拆分。支持页与验证页均生成中英文版本。

证据中的核心、compat、集成包与 DeepSpeed 版本必须严格匹配 `compatibility.json`。记录的 adapter 文件清单与 SHA256 必须匹配当前运行时，包括新增/删除文件。单设备运行只能声明实际测得的硬件名称。


<a id="validation-template"></a>

## 验证记录模板

`tasks.json` 只保存简短双语任务名称，键必须与发现的任务完全一致。`scope.json` 与 `results.json` 同时生成支持页和验证页。每任务有稳定锚点和设备表（有记录时包含 CPU）：选定范围、结果、可读执行证据、未覆盖范围。计划、失败、阻塞及不适用记录保持可见；只有验证过的通过声明才能在所记录范围内显示部分验证或已验证。新增示例通过声明需要 `selection`（reason、target_level、command、reference_command）、models 及 parameters（dtype、input）。`run_id` 必须匹配实际候选端设备证据。执行 `python tools/support_matrix.py --update`，CI 拒绝手改任一生成页。不要新增日期报告或在正文复制维护运行结果。

支持表沿用 vLLM 模板：第一行统一为单测，其后列出全部官方示例任务目录。内部 CLI 工具保留在源码记录与教程导航中。展示名称只在 `tasks.json` 维护，目录分组由 `tools/examples_inventory.py` 管理。支持表每行三种加速芯片均链接到对应的稳定验证标题；验证页不展示空执行章节或 host 契约摘要。

`tasks.json` 的键顺序是两份生成页的人工实施优先级，单测固定在最前。新增任务须明确插入位置，不按名称或验证状态自动排序。

支持表仅展示 NVIDIA / CUDA、AMD / ROCm、Ascend。CPU 用于内部回归和数值对拍，已有 CPU 证据保留在验证记录中；每个示例无需先通过 CPU 验收。CUDA 可直接与同一设备上的独立原生 PyTorch 对拍，ROCm、Ascend 同理；前向、相关参数与输入梯度、容差、实际设备放置及零 fallback 要求保持不变。

任务边界按具体场景维护；同场景的模型、芯片和启动配置合并。`tools/task_sources.py` 记录完整脚本归属，新脚本需先审查场景，再更新清单与双语名称。任务顺序以 `tasks.json` 为准：常用核心任务、扩展功能、规模化、专项与测速。
