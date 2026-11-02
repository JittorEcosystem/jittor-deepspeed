# Support records

[中文](README.md) · [English](README.en.md)

`scope.json` records capability groups, official catalog_refs, precise test_nodes and four hardware statuses. `results.json` separates controlled host baseline from runtime_runs, which are currently empty. `case.template.json` supplies fields for a new scenario: copy into scope.cases and fill official references; it is not evidence. `upstream-suites.json` is only an executable official selection.

Review external runner evidence before importing it into results.runtime_runs under a stable run_id. Fill exact nodeids, hardware names and matching run_id, then regenerate. Validation rejects host evidence, device/hardware/source mismatches and unexecuted/skipped/xfail/failed nodes. Passing a few tests cannot establish an entire category: split scenarios and state boundaries. The only human support matrix is docs/support.md and its English counterpart.

Evidence versions must exactly match `compatibility.json` for core, compat, integration and DeepSpeed. The recorded adapter file inventory and SHA256 must match the current runtime, including added/deleted files. A single-device run can claim only its measured hardware name.

Official user scope now has a generated main matrix covering workflows, actual config classes/fields, ZeRO stages, optimizers, schedules and tutorials. Source coverage and adapter host contracts are separate appendices; discovery is not device acceptance. `tools/feature_inventory.py` scans fixed sources without imports. Run `--update` to add new unverified entries while preserving evidence. CI rejects missing/stale rows. Removals/narrowing require `--review-removals "reason"`, retaining prior rows for review; accepted source changes require an explicit evidence review. Runtime snapshots are reference data only.
