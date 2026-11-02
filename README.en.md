# Jittor DeepSpeed

[中文](README.md) · [Documentation](docs/index.en.md)

Integration for a pinned version of **DeepSpeed** with **Jittor + jittor-compat**. After installing and enabling the Jittor frontend, use the official `deepspeed.initialize` and Engine APIs.

## Versions and status

| Component | Paired version |
|---|---|
| DeepSpeed | 0.19.7 |
| Jittor / jittor-compat | 2.0.2 |
| This adapter | 2.0.0.dev1 (development) |

Current validation covers host adaptation and tooling contracts. Real device execution, complete training, numerical parity and performance remain unverified; the adapter explicitly rejects DeepCompile and elastic launch. See [feature and hardware support](docs/support.en.md) for CPU, CUDA, ROCm and Ascend status. [compatibility.json](compatibility.json) records pinned source commits and version constraints.

## Getting started

1. Follow [installation and execution](docs/quickstart.en.md) to install paired dependencies, enable the Jittor frontend and try the minimal training example.
2. Use the [pinned official tutorials](docs/upstream-guide.en.md) with official APIs, checking the acceptance status of the features you need.
3. Once your target task runs, follow the [benchmark guide](docs/benchmarks.en.md) to compare training-step latency and throughput.

## Documentation

| I want to… | Entry point |
|---|---|
| Install and try running | [Installation and execution](docs/quickstart.en.md) |
| Check a feature or hardware platform | [Feature and hardware support](docs/support.en.md) |
| Use official tutorials and examples | [Official tutorial guide](docs/upstream-guide.en.md) |
| Run tests and inspect current acceptance | [Testing and validation](docs/testing.en.md) |
| Compare latency and throughput | [Benchmarks](docs/benchmarks.en.md) |
| Upgrade integration or create another adapter | [Development and maintenance](docs/development.en.md) |

## Repository layout

```text
jittor_deepspeed/  DeepSpeed-specific integration
upstream/         Pinned official sources, tests and provenance checks
tests/            Adapter tests
examples/         Minimal integration examples
support/          Support claims, current evidence and scenario templates
tools/            Testing, benchmarking and maintenance tools
docs/             User and maintainer documentation
```

Each downstream project has its own repository. General computation fixes belong in Jittor; public Torch semantics belong in jittor-compat. This repository owns DeepSpeed-specific integration, with support claims based on its own executed tests. Pending entries in the official capability inventory do not imply support.

[License](LICENSE.txt) · [Official DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
