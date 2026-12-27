## Tooling

Always run Python project tooling with `uv run` (e.g. `uv run python`, `uv run pytest`, `uv run ruff`, `uv run ty check`), never bare.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `Afterstone/project-planner` via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Canonical triage roles mapped to matching default label strings (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one glossary at `docs/GLOSSARY.md` and ADRs in `docs/adr/`. See `docs/agents/domain.md`.

### Gotchas

Known pitfalls and workarounds: see `docs/agents/gotchas.md`.
