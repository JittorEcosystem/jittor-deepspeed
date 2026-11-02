# Official sources and capability discovery

[中文](README.md) · [English](README.en.md)

`deepspeed/` preserves official source bytes at the fixed commit and its Apache-2.0 LICENSE. Only tests, tutorials, README and LICENSE are selected; installed DeepSpeed provides runtime code.

`lock.json` pins repository, commit, selection and every SHA256; verification rejects added, removed or changed files. `catalog.json` derives 334 discovery entries from test/tutorial paths with fixed links and categories. It is neither a collected pytest node list nor 334 supported features. Regenerate after changing discovery rules; re-export and review hashes on upstream upgrades. Original tutorials retain their upstream language.
