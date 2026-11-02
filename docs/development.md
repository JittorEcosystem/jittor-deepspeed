# 维护流程

[中文](development.md) · [English](development.en.md)

先同步远端，再分类问题：通用计算修回 Jittor，公共 Torch 行为修回 compat，DeepSpeed 私有接口才在本仓修改。运行时 version/source/rollback guards 不得放宽。

升级上游时从固定提交重新导出 `tests/`、`docs/_tutorials/`、LICENSE 和 README，逐字保留文件；更新 lock、runtime 私有源码 hash、pyproject 和 compatibility 清单。能力 catalog 从固定文件路径再生成，分类是发现辅助，不是完整 API 保证；维护者应把大类拆成有具体 test_nodes 的验收场景。新增支持先运行官方测试和真实设备，再记录版本、硬件、节点与真实结果。不得将 fake fixtures 或 ZeRO 0 替代 ZeRO 2 验收。

```bash
python tools/upstream_inventory.py --update-catalog
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/support_matrix.py
python -m pytest -q
python -m build --no-isolation --outdir "$STATE/artifacts"
python tools/check_artifacts.py "$STATE/artifacts"
```

CI 仅执行 host 契约、元数据/支持表校验与 wheel/sdist 审计；不会以 CI 绿灯替代真实设备验收。构建目录必须在仓库外且为空。

官方用户范围主表从实际流程、配置类及字段、ZeRO 各阶段、优化器、调度和教程生成；源码覆盖与 adapter host 契约分别放附表，发现不等于设备验收。`tools/feature_inventory.py` 对固定来源做无导入扫描，`--update` 将新增条目登记为未验证并保留原证据。CI 拒绝缺行或过期条目；删除/缩小来源必须传入 `--review-removals "原因"` 并保留旧行审核，已验收来源变化必须先复核证据。运行时快照仅作参考数据。
