# Test layers and official tests

[中文](testing.md) · [English](testing.en.md)

Host tests use controlled framework fixtures for source/version guards, transactions and forwarding without JIT. The 21 numerical cases in `tests/test_runtime_norm.py` require a separate activated Jittor frontend. The snapshot has 377 files under tests (including helpers), 1457 files overall; these are not passing-test counts.

The runner selects only `support/upstream-suites.json`: config selects `tests/unit/runtime/test_ds_config_model.py` and `tests/unit/runtime/zero/test_zero_config.py`; engine selects `tests/unit/runtime/test_ds_initialize.py`; zero selects `tests/unit/runtime/zero/test_zero_context.py`. Other optimizer, inference, offload and communication tests are not selected: this is not full acceptance. Original conftest, marks and distributed launch behavior remain intact and require their dependencies/hardware. A parent-process device probe cannot establish worker placement; distributed acceptance needs independent worker evidence.

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
python tools/upstream_inventory.py
# Activated Jittor environment, separate from host contracts:
python -m pytest -q --runtime tests/test_runtime_norm.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite config --evidence "$STATE/config.json"
```

The runner disables external pytest autoload/environment options and snapshot caches; empty collection or all skip/xfail fails. Evidence contains setup/call/teardown per node. Raw JSON must be external and cannot overwrite an existing file.

The runner stages unchanged official tests in an external temporary tree without the reference runtime sources. This prevents the official conftest path setup from shadowing the installed DeepSpeed package.

The support page aggregates official tests into one row. The full test-module inventory and individual device/evidence mappings remain in [scope.json](../support/scope.json); actual runtime records are in [results.json](../support/results.json). Passing some recorded nodes means partial coverage, never full-suite acceptance.
