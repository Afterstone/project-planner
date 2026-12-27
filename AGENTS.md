## Tooling

Always run Python project tooling with `uv run` (e.g. `uv run python`, `uv run pytest`, `uv run ruff`, `uv run ty check`), never bare.

Validation: run `uv run prek run --all-files` for lint, format, type, and security checks, and `uv run pytest` for tests.

## Git worktrees

Use a separate worktree when work should not touch the primary checkout.

- Create a branch with `git worktree add -b <branch> <path> <base>`. If your harness's worktree tool leaves a detached HEAD, run `git switch -c <branch>` before committing.
- Keep worktrees in a writable location such as `~/.local/share/opencode/worktree/...`; paths outside the sandbox workspace are not writable.
- Leave worktrees you did not create untouched — they may hold another session's uncommitted changes.
- When finished, push or commit the work, then remove the worktree with `git worktree remove <path>`.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `Afterstone/project-planner` via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical triage roles mapped to matching default label strings (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one glossary at `docs/GLOSSARY.md` and ADRs in `docs/adr/`. See `docs/agents/domain.md`.

### Gotchas

Known pitfalls and workarounds: see `docs/agents/gotchas.md`.
