# Support records

[中文](README.md) · [English](README.en.md)

`scope.json` records capability groups, official catalog_refs, precise test_nodes and four hardware statuses. `results.json` separates controlled host baseline from runtime_runs, which are currently empty. `case.template.json` supplies fields for a new scenario: copy into scope.cases and fill official references; it is not evidence. `upstream-suites.json` is only an executable official selection.

Review external runner evidence before importing it into results.runtime_runs under a stable run_id. Fill exact nodeids, hardware names and matching run_id, then regenerate. Validation rejects host evidence, device/hardware/source mismatches and unexecuted/skipped/xfail/failed nodes. Passing a few tests cannot establish an entire category: split scenarios and state boundaries. The only human support matrix is docs/support.md and its English counterpart.

Evidence versions must exactly match `compatibility.json` for core, compat, integration and DeepSpeed. The recorded adapter file inventory and SHA256 must match the current runtime, including added/deleted files. A single-device run can claim only its measured hardware name.

The support table contains original official tests and statically verified standalone CLI modules only. Configuration classes, internal symbols, source groups and tutorial documents remain provenance references, not support entries. `tools/feature_inventory.py --update` adds entries as unverified while preserving evidence; removals require an explicit `--review-removals` reason. CI checks exact discovery coverage. Runtime snapshots are reference data only.
