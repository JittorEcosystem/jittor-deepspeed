# Official sources and capability discovery

[中文](README.md) · [English](README.en.md)

`deepspeed/` preserves official source bytes at the fixed commit and its Apache-2.0 LICENSE. The snapshot includes tests, tutorials, README, LICENSE and complete deepspeed sources (including native kernels and nested licenses) for static provenance analysis. Tests still import the installed DeepSpeed package, not snapshot runtime sources.

`lock.json` pins repository, commit, selection and every SHA256; verification rejects added, removed or changed files. `catalog.json` derives 1369 discovery entries from test/tutorial/runtime source paths with fixed links and categories. It is neither a collected pytest node list nor 1369 supported features. Regenerate after changing discovery rules; re-export and review hashes on upstream upgrades. Original tutorials retain their upstream language.

Official user scope now has a generated main matrix covering workflows, actual config classes/fields, ZeRO stages, optimizers, schedules and tutorials. Source coverage and adapter host contracts are separate appendices; discovery is not device acceptance. `tools/feature_inventory.py` scans fixed sources without imports. Run `--update` to add new unverified entries while preserving evidence. CI rejects missing/stale rows. Removals/narrowing require `--review-removals "reason"`, retaining prior rows for review; accepted source changes require an explicit evidence review. Runtime snapshots are reference data only.

The upstream `deepspeed/accelerator`, `deepspeed/ops/csrc` and `deepspeed/ops/op_builder` symlink aliases are recorded in `lock.json.source_aliases`; this reference snapshot stores their original top-level `accelerator/`, `csrc/`, `op_builder/` targets as ordinary files instead of duplicating symlinks. Native sources and nested license files retain upstream bytes.
