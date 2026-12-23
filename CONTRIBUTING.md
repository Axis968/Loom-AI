# Contributing to Loom AI

Thanks for helping build Loom AI.

## First steps
1. Read [README.md](README.md) and [ROADMAP.md](ROADMAP.md).
2. Pick one small task and check for overlapping work.
3. Create a branch such as `feature/hardware-detection`.
4. Make a focused change and include tests or a reproducible manual test.
5. Open a pull request describing what changed and what was actually tested.

## Where to contribute

Current responsibilities include technical direction and model architecture, ML training and runtime, and independent QA/evaluation.

Two areas seeking contributors:

- **French dialogue data engineer:** document provenance and reuse terms, deduplicate by dialogue family, and validate human-authored multi-turn exchanges across disjoint splits. Share aggregate checks, not private examples.
- **Full-stack developer (Loom Studio):** connect native inference to the existing interface; add an integration test covering model selection, streaming and explicit errors. No silent fallback.

Start by opening a focused issue with one deliverable and a test that can be performed without private weights or evaluation data.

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

## Nérial collaboration

| Branch | Scope |
|---|---|
| main | Reviewed releases only |
| develop | Integration and CPU CI |
| research/nerial | Model, tokenizer and tests |
| infra/distributed | Offline worker contract and aggregation |
| train/nerial | Training and CUDA measurements |
| data/nerial | Dataset validation and provenance |

Use the same release commit for comparable runs. For changes, branch from current develop, coordinate ownership and open a PR back to develop. Update shared branches only by fast-forward or reviewed merges. Promote develop to main by PR after CPU checks and review. Never force-push. See [team protocol](nerial/docs/TEAM-PROTOCOL.md).

Run `python -m unittest discover -s nerial/tests -v` and, with Micro dependencies, `python -m pytest -q tests`. Inspect the staged diff and file list. Keep raw logs, weights, credentials, hidden tests and corpora outside Git. Only share sanitized metrics. Changes to reference data require a new version and reviewed digests.

## Licensing
The code is released under the MIT License (see [LICENSE](LICENSE), added 2026-12-21). By contributing, you agree that your contributions are licensed under the same terms. Third-party corpora and dependencies keep their own licenses.
