# Contributing to Loom AI

Thanks for helping build Loom AI.

## First steps
1. Read [README.md](README.md) and [ROADMAP.md](ROADMAP.md).
2. Pick one small task and check for overlapping work.
3. Create a branch such as `feature/hardware-detection`.
4. Make a focused change and include tests or a reproducible manual test.
5. Open a pull request describing what changed and what was actually tested.

## Branch policy
- Do **not** push directly to `main`.
- Do not force-push shared branches.
- Avoid unrelated refactors.
- Coordinate before modifying another contributor's area.
- Never commit secrets, passwords, tokens, private data or large model weights.

## Pull request checklist
- [ ] Small, specific scope
- [ ] Clear explanation of behavior
- [ ] Tests run (include commands and outcomes)
- [ ] Unsupported cases documented
- [ ] No fabricated benchmarks or untested compatibility claims
- [ ] Documentation updated if needed

## For contributors on free / limited AI plans
- Read only files relevant to the task.
- Avoid full-repository rewrites and unnecessary subagents.
- Work on one milestone at a time.
- Report blockers succinctly.

## Initial task idea
Implement hardware detection for Ryzen 7 5700X / RTX 3050 8 GB / 16 GB RAM. Return structured data; do not assume sensors or APIs are always available.

## Licensing
The code is released under the MIT License (see [LICENSE](LICENSE), added 2026-12-21). By contributing, you agree that your contributions are licensed under the same terms. Third-party corpora and dependencies keep their own licenses.
