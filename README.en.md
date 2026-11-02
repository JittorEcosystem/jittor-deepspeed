# Jittor DeepSpeed

[中文](README.md)

Use a pinned DeepSpeed release through the Jittor compatibility layer. This repository owns DeepSpeed-private integration while preserving its Engine and public APIs.

| Component | Version |
|---|---|
| DeepSpeed | 0.19.7, source and critical file hashes pinned |
| Jittor / jittor-compat | 2.0.2 |
| jittor-deepspeed | 2.0.0.dev1 |

The standalone repository passes 30 host contracts. Real tensors, devices and complete training need separate acceptance.

- [Installation and usage](docs/quickstart.en.md)
- [Feature and hardware support](docs/support.en.md)
- [Testing and maintenance](docs/development.en.md)
- [Official tutorials](https://www.deepspeed.ai/tutorials/)

Runtime code lives in `jittor_deepspeed/`, tests in `tests/`; wheels contain no tests. General tensor fixes belong in Jittor, public Torch semantics in compat.

[Apache 2.0 license](LICENSE.txt)
