# Loom AI

**Adaptive intelligence. Only what you need, when you need it.**

Loom AI is an early-stage collaborative project exploring modular, resource-aware artificial intelligence. Our goal is to make local AI practical on more devices by loading only the models and tools needed for a request.

> **Status: early planning.** There is no completed inference engine, published benchmark or verified multi-device support yet.

## Goals

- **Efficient:** minimize unnecessary RAM, VRAM and compute use.
- **Adaptive:** route requests to an appropriate capability.
- **Local-first:** avoid requiring paid cloud APIs for core local functionality.
- **Portable:** validate on desktop first, expand across supported hardware.
- **Measurable:** compare speed, quality and memory usage against clear baselines.

## Proposed architecture

```text
User request
     |
Task router
     |
Hardware-aware planner <--- CPU / RAM / GPU / VRAM detector
     |
On-demand model / tool loader
     |
Inference backend + memory manager
     |
Response
```

This is a **design target**, not a claim of implemented functionality. Using separate specialist models is not equivalent to sparse expert activation within one MoE neural network.

## Development roadmap

| Phase | Deliverable | Status |
| --- | --- | --- |
| 0 | Repository and collaboration documentation | Started |
| 1 | Hardware detection with structured output | Planned |
| 2 | One functioning local inference backend | Planned |
| 3 | Task routing with fallbacks | Planned |
| 4 | On-demand loading and memory limits | Planned |
| 5 | Reproducible benchmarks | Planned |
| 6 | Usable app/API and broader compatibility tests | Planned |

Read the full [roadmap](ROADMAP.md).

## Reference hardware for initial tests

- Ryzen 7 5700X
- RTX 3050 8 GB
- 16 GB DDR4 RAM
- Windows

Compatibility and performance on this machine remain to be tested.

## Getting started

The implementation language and inference backend are not finalized. **There are no runnable installation steps yet.** Contributors can start with the [contribution guide](CONTRIBUTING.md) and the [roadmap](ROADMAP.md).

The first proposed coding task is a hardware-detection module that reports CPU, RAM, GPU and VRAM, using `unknown` when a measurement is unavailable.

## Contributing

Create feature branches and submit pull requests. Avoid direct commits to `main` for future implementation work. Keep tasks small, especially when using AI assistants with limited usage quotas.

## License

A license has not yet been chosen. While this repository is public, that does **not** by itself grant rights to reuse or redistribute its contents. An appropriate open-source license should be added before describing the code as licensed open source.

Maintained in [Axis968/Loom-AI](https://github.com/Axis968/Loom-AI).
