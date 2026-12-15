# AGENTS.md

Basalt is a local inference engine built for NVIDIA Blackwell (sm_120, and sm_121 on the integrated Blackwell of an Arm64
machine) on Linux and Windows. A model runs on one Blackwell GPU, optionally with more GPUs as peer expert tiers, and, for the mixture-of-experts models, system RAM holding the rest (a dense model runs fully on one GPU). The C++/CUDA engine is in `src/` and `include/`, each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is in `serve/`.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Don’t claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits).
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**

## Fork docs (basalt-small)

Upstream's docs stay as they are. The fork's own [FORK.md](FORK.md) is written for a person, not an agent. When the
fork adds a model or changes how one is built, give it a `FORK.md` section in this order:

1. **Commands first:** download, convert and `basalt serve`, copy-pasteable, with one line per variant (no drafter, a
   smaller tier).
2. **A small results table:** size, KLD against BF16, decode and prompt speed, with the GPU and power limit, linking to
   the full numbers in `docs/models/` and `docs/precision/`.
3. **Then the reasoning** (`### Notes` or `### Why it's done this way`): why this pack, what was tried and lost, limits
   and open issues, in plain sentences.

Also add the model's row to the table at the top of `FORK.md`, and a bullet for any shared-code change under "What the
fork changes in Basalt". Keep the detail in the model's guide; `FORK.md` keeps the steps short and drops no fact the
guide doesn't carry.
