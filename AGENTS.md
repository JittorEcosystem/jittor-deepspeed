# Repository rules

- Own only DeepSpeed-private integration. General tensor/device capabilities belong in Jittor; public Torch semantics belong in jittor-compat.
- Synchronize the target remote branch before edits and preserve local work. Source, version and rollback guards must remain fail-closed.
- Host tests use controlled fake framework/library modules and real compat mechanisms. They do not establish numerical, device or training support.
- Run real tensor tests separately with an activated Jittor frontend; record the actual device and avoid CPU fallback claims.
- Run host contracts and wheel/sdist checks before committing. Keep logs, environments, model data and build artifacts outside this checkout.
- Keep Chinese and English documentation paired. Preserve original licenses, fixture attribution and version/source identities.
- Stage only task files. Publish or push only when requested.

- `docs/support*.md` and `docs/validation*.md` are generated together by `tools/support_matrix.py`; never edit statuses, anchors or report sections manually. Keep one task row, three accelerator links and the fixed validation format. Update scope/evidence and bilingual task names instead.

- Follow the vLLM support/validation template: the first row is the single unit-test group; every subsequent row is an official example task directory. Never add internal CLI, source-module, diagnostic or helper rows. Keep all discovered example directories; group model/device/script variants within their task.
- Bilingual task names live only in `support/tasks.json`; code owns directory grouping, not display labels. Each support row has exactly three accelerator links to its stable validation anchor.
- Keep support-page prose to the short navigation intro. Validation pages show selection/results tables, selected configurations and actual execution records; omit empty execution sections and host-contract summaries. Keep acceptance rules in testing docs. Preserve underlying scope/evidence when removing a display row.
- Run inventory checks, support/validation generation checks, host regressions and wheel/sdist checks after template changes.

- Implementation priority: keep unit tests first; `support/tasks.json` key order is the sole manual order for the remaining tasks in both support and validation pages. Review priorities by common workflows, mainstream extensions, distributed scaling, then specialist performance/integrations. Explicitly place each new task; never sort alphabetically or by validation status. Keep states, evidence, grouping and anchors unchanged when reordering.

- Display and evidence devices are separate: support pages show CUDA, ROCm and Ascend; validation records, scopes and runners retain CPU. CPU is an internal regression/numerical reference path, not a per-example prerequisite for accelerator acceptance. Compare directly with independent native PyTorch on the same accelerator, preserving numerical, gradient, device-placement and zero-fallback criteria.

- Validation pages show a CPU row only when that task has a recorded CPU selection, state or run. Omit empty CPU placeholders; preserve recorded CPU tests and comparisons.

- Treat category directories as navigation, not a shared acceptance task. Pin-memory benchmarks have separate task rows for activation, gradients, model tensors, transfers, CPU pinning and DeepCompile. The parent row covers only `zero3_offload_bench.py`; new child directories or root scripts require explicit classification, and `common.py` is a helper.

- Review every official example against `tools/task_sources.py`: each script has exactly one semantic task owner. A new nested script requires explicit review, even under an existing directory. Independent algorithms/workflows stay separate; model/device/launcher variants stay together. Order core training/inference before extensions, scaling and specialist benchmarks. Preserve per-source evidence when regrouping.
