# Support records

[中文](README.md) · [English](README.en.md)

`scope.json` records capability groups, official catalog_refs, precise test_nodes and four hardware statuses. `results.json` separates controlled host baseline from runtime_runs. `case.template.json` supplies fields for a new scenario: copy into scope.cases and fill official references; it is not evidence. `upstream-suites.json` defines official test selections.

Review external runner evidence before importing it into results.runtime_runs under a stable run_id. Fill exact nodeids, hardware names and matching run_id, then regenerate. Validation rejects host evidence, device/hardware/source mismatches and unexecuted/skipped/xfail/failed nodes. Split scenarios by their measured scope. Support and validation pages are generated in Chinese and English.

Evidence versions must exactly match `compatibility.json` for core, compat, integration and DeepSpeed. The recorded adapter file inventory and SHA256 must match the current runtime, including added/deleted files. A single-device run can claim only its measured hardware name.


<a id="validation-template"></a>

## Validation template

`tasks.json` contains concise bilingual task names only; its keys must exactly match discovered tasks. `scope.json` and `results.json` generate both support and validation pages. Each task has a stable anchor and a four-device table: selected scope, result, readable execution evidence and remaining scope. Plans, failed runs, blocked and not-applicable records remain visible; only validated passing claims can show partial verification. New CLI claims require `selection` (reason, target_level, command, reference_command), models and parameters (dtype, input). `run_id` must match actual candidate backend/device evidence. Existing numerical/source guards remain mandatory. Run `python tools/support_matrix.py --update`; CI rejects hand edits to either generated page. Do not add dated reports or copy runtime results into prose.
