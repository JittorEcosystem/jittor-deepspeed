# Support records

[中文](README.md) · [English](README.en.md)

`scope.json` records capability groups, official catalog_refs, precise test_nodes and four hardware statuses. `results.json` separates controlled host baseline from runtime_runs. `case.template.json` supplies fields for a new scenario: copy into scope.cases and fill official references. `upstream-suites.json` defines official test selections.

Review external runner evidence before importing it into results.runtime_runs under a stable run_id. Fill exact nodeids, hardware names and matching run_id, then regenerate. Validation rejects host evidence, device/hardware/source mismatches and unexecuted/skipped/xfail/failed nodes. Split scenarios by their measured scope. Support and validation pages are generated in Chinese and English.

Evidence versions must exactly match `compatibility.json` for core, compat, integration and DeepSpeed. The recorded adapter file inventory and SHA256 must match the current runtime, including added/deleted files. A single-device run can claim only its measured hardware name.


<a id="validation-template"></a>

## Validation template

`tasks.json` contains concise bilingual task names only; its keys must exactly match discovered tasks. `scope.json` and `results.json` generate both support and validation pages. Each task has a stable anchor and a device table including recorded CPU configurations: selected scope, result, readable execution evidence and remaining scope. Plans, failed runs, blocked and not-applicable records remain visible; only validated passing claims can show partial or complete verification within their recorded scope. New example claims require `selection` (reason, target_level, command, reference_command), models and parameters (dtype, input). `run_id` must match actual candidate backend/device evidence. Run `python tools/support_matrix.py --update`; CI rejects hand edits to either generated page. Do not add dated reports or copy runtime results into prose.

The support table follows the vLLM template: one unit-test row first, followed by all official example task directories. Internal CLI tools stay in source records and tutorial navigation. Display names come only from `tasks.json`; grouping rules live in `tools/examples_inventory.py`. Each support row links the three accelerators to one stable validation section. Empty execution sections and host-contract summaries are omitted.

`tasks.json` key order is the manual implementation priority for both generated pages, after the unit-test row. Place new tasks explicitly; never alphabetize or sort by verification status.

The support table shows NVIDIA / CUDA, AMD / ROCm and Ascend. CPU remains available for internal regressions and numerical comparisons, with existing CPU evidence retained in validation records; CPU acceptance is not a prerequisite for each example. Validate CUDA directly against independent native PyTorch on the same device, and follow the same rule for ROCm and Ascend. Forward outputs, relevant parameter and input gradients, tolerances, actual device placement and zero fallback remain required.

Task boundaries follow concrete workflows; model, device and launcher variants stay together. `tools/task_sources.py` records complete script ownership. Review a new script’s workflow before updating this inventory and bilingual names. `tasks.json` orders core workflows, extensions, scaling, then specialist tasks and benchmarks.
