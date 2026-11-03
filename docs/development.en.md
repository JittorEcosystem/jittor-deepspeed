# Maintenance

[中文](development.md) · [English](development.en.md)

Synchronize the remote first. Fix general computation in Jittor, public Torch behavior in compat, and only DeepSpeed-private interfaces here. Preserve strict version/source/rollback guards.

On upgrades, export `tests/`, `docs/_tutorials/`, LICENSE and README from one fixed commit without modifications; update lock, runtime private-source hashes, pyproject and compatibility metadata together. Regenerate the path-based catalog and record precise test_nodes for each acceptance scenario. Accept support only after official tests and real-device execution, recording versions, hardware, nodes and outcomes. Verify each claimed ZeRO stage on its target device.

```bash
python tools/upstream_inventory.py --update-catalog
python tools/feature_inventory.py --update
python tools/support_matrix.py --update
python tools/upstream_inventory.py
python tools/support_matrix.py
python -m pytest -q
python -m build --no-isolation --outdir "$STATE/artifacts"
python tools/check_artifacts.py "$STATE/artifacts"
```

CI runs host contracts, metadata/generated-document validation and wheel/sdist auditing. Build into an empty external directory.

The support table starts with unit tests, followed by all DeepSpeedExamples task directories. Public CLI tools remain in tutorial navigation and source records. `tools/feature_inventory.py --update` adds entries as unverified while preserving evidence; removals require an explicit `--review-removals` reason. CI checks exact discovery coverage.

DeepSpeedExamples has an independent source pin in `upstream/examples-lock.json`. Its complete Git tree is checked offline, and task directories are discovered from that tree. Review task grouping and bilingual descriptions when updating the pin; every runnable example must be assigned to a task or an explicit exclusion. Example evidence must also record `examples_commit`.

To update the example pin after syncing the official checkout:

```bash
python tools/examples_inventory.py --checkout "$EXAMPLES_CHECKOUT" --update
python tools/upstream_inventory.py --update-catalog
python tools/feature_inventory.py --update
python tools/support_matrix.py --update
```

Task order follows implementation priority: unit tests first, then the key order in `support/tasks.json` for both support and validation pages. Explicitly place new tasks by common workflows, mainstream extensions, distributed scaling, then specialist performance or integrations; do not alphabetize or sort by verification status.

The support table shows NVIDIA / CUDA, AMD / ROCm and Ascend. CPU remains available for internal regressions and numerical comparisons, with existing CPU evidence retained in validation records; CPU acceptance is not a prerequisite for each example. Validate CUDA directly against independent native PyTorch on the same device, and follow the same rule for ROCm and Ascend. Forward outputs, relevant parameter and input gradients, tolerances, actual device placement and zero fallback remain required.
