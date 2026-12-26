# Loom AI: initial design note

**Adaptive intelligence. Only what you need, when you need it.**

Loom AI is an early-stage collaborative project exploring modular, resource-aware artificial intelligence. Our goal is to make local AI practical on more devices by loading only the models and tools needed for a request.

> **Historical planning note.** This document records the starting assumptions, before the first prototype was released. The milestones below are not current status. See the [project status](ETAT-DU-PROJET.md) for what has actually been tested.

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

Read the full [roadmap](../ROADMAP.md).

## Reference hardware for initial tests

- Ryzen 7 5700X
- RTX 3050 8 GB
- 16 GB DDR4 RAM
- Windows

This was a proposed reference configuration, not a benchmark. See the [published Micro measurements](BENCHMARKS.md) for the machines actually tested.

## Getting started

The language and backend were open questions when this plan was written. Today, start with the [repository guide](../README.md), [contribution guide](../CONTRIBUTING.md) and [current roadmap](../ROADMAP.md).

The first proposed coding task was a hardware-detection module that reports CPU, RAM, GPU and VRAM, using `unknown` when a measurement is unavailable.

## Contributing

Create feature branches and submit pull requests. Avoid direct commits to `main` for future implementation work. Keep tasks small, especially when using AI assistants with limited usage quotas.

## License

The repository code is now published under the [MIT License](../LICENSE). The code license does not grant redistribution rights for private checkpoints, tokenizers, third-party data or dependencies.

Maintained in [Axis968/Loom-AI](https://github.com/Axis968/Loom-AI-Private).
