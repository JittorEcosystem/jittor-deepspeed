# Official sources and capability discovery

[中文](README.md) · [English](README.en.md)

`deepspeed/` preserves official source bytes at the fixed commit and its Apache-2.0 LICENSE. The snapshot includes tests, tutorials, README, LICENSE and complete deepspeed sources (including native kernels and nested licenses) for static provenance analysis. Tests still import the installed DeepSpeed package, not snapshot runtime sources.

`lock.json` pins repository, commit, selection and every SHA256; verification rejects added, removed or changed files. `catalog.json` derives 1369 discovery entries from test/tutorial/runtime source paths with fixed links and categories. Re-export and review hashes on upstream upgrades. Original tutorials retain their upstream language.

The support table groups official tests and documented public CLI tasks. Generation and evidence review: [development](../docs/development.en.md), [record format](../support/README.en.md).
