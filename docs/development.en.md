# Maintenance

[中文](development.md) · [English](development.en.md)

Synchronize the remote first. Fix general computation in Jittor, public Torch behavior in compat, and only DeepSpeed-private interfaces here. Preserve strict version/source/rollback guards.

On upgrades, export `tests/`, `docs/_tutorials/`, LICENSE and README from one fixed commit without modifications; update lock, runtime private-source hashes, pyproject and compatibility metadata together. The regenerated path-based capability catalog assists discovery, not complete API coverage; maintainers should split groups into scenarios with precise test_nodes. Accept support only after official tests and real-device execution, recording versions, hardware, nodes and outcomes. Fake fixtures or ZeRO 0 cannot establish ZeRO 2 acceptance.

```bash
python tools/upstream_inventory.py --update-catalog
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/support_matrix.py
python -m pytest -q
python -m build --no-isolation --outdir "$STATE/artifacts"
python tools/check_artifacts.py "$STATE/artifacts"
```

CI runs only host contracts, metadata/matrix validation and wheel/sdist auditing; green CI does not replace hardware acceptance. Build into an empty external directory.

The support table contains original official tests and statically verified standalone CLI modules only. Configuration classes, internal symbols, source groups and tutorial documents remain provenance references, not support entries. `tools/feature_inventory.py --update` adds entries as unverified while preserving evidence; removals require an explicit `--review-removals` reason. CI checks exact discovery coverage. Runtime snapshots are reference data only.
