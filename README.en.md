# jittor-deepspeed

[中文](README.md) · [English](README.en.md) · [Documentation](docs/index.en.md)

DeepSpeed integration for Jittor, preserving the official `deepspeed.initialize` and Engine APIs. Public Torch semantics belong in jittor-compat; general computation and device capabilities belong in Jittor. This repository owns DeepSpeed-private adaptation, paired tests and usage tools.

Pinned DeepSpeed **0.19.7** at `f5af15c2b4da10411e340850c00ba0cb5b14fd87`; Jittor and jittor-compat are pinned to `0a23c2410cf3571e15200466b4caf4019f90d8cf`. [compatibility.json](compatibility.json) records machine-checked constraints. Only host contracts are accepted; complete training, hardware support and performance are unverified.

- [Installation and example](docs/quickstart.en.md)
- [Official tutorials](docs/upstream-guide.en.md) · [Testing](docs/testing.en.md) · [Benchmarks](docs/benchmarks.en.md)
- [Single feature/hardware support matrix](docs/support.en.md) · [Development](docs/development.en.md)

`jittor_deepspeed/` is the wheel runtime; `tests/` contains host contracts and separately executed numerical tests; `examples/` preserves official APIs; `tools/` provides verification and measurement. `upstream/` contains the fixed official snapshot, hashes and discovery catalog. `support/` contains scope, evidence and templates used to generate the matrix. See [upstream records](upstream/README.en.md) and [support records](support/README.en.md) for JSON meanings. Keep raw execution data outside the checkout.

Official user scope now has a generated main matrix covering workflows, actual config classes/fields, ZeRO stages, optimizers, schedules and tutorials. Source coverage and adapter host contracts are separate appendices; discovery is not device acceptance. `tools/feature_inventory.py` scans fixed sources without imports. Run `--update` to add new unverified entries while preserving evidence. CI rejects missing/stale rows. Removals/narrowing require `--review-removals "reason"`, retaining prior rows for review; accepted source changes require an explicit evidence review. Runtime snapshots are reference data only.
