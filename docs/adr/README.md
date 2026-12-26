# Architectural Decision Records

This folder contains the Architectural Decision Records (ADRs) for project-planner. We use the [MADR](https://adr.github.io/madr/) format so decisions have a consistent, reviewable structure.

Use the vocabulary defined in `docs/GLOSSARY.md` when writing ADRs.

## Folder structure and status

ADRs are filed by status so it is easy to see what is current, under review, or historical.

| Status | Location | Meaning |
| --- | --- | --- |
| Accepted | `docs/adr/` (root) | Current decisions in force |
| Proposed | `docs/adr/proposed/` | Decisions under review |
| Rejected | `docs/adr/rejected/` | Decisions considered and not adopted |
| Superseded | `docs/adr/superseded/` | Decisions replaced by a later ADR |

When a decision changes:

- Write a new ADR rather than rewriting the old one.
- Mark the old ADR's status as `superseded by ADR-NNNN` and move it to `superseded/`.
- Keep rejected and superseded ADRs for history; do not delete them.

## Naming and numbering

- File names are `NNNN-short-kebab-case-title.md`, using a zero-padded four-digit number.
- Numbers are sequential across all status folders and are never reused.
- Scan all folders in `docs/adr/` for the highest existing number before creating a new ADR.
- Set the status to match the folder: `proposed` in `proposed/`, `rejected` in `rejected/`, `superseded by ADR-NNNN` in `superseded/`, and `accepted` in the root.
- Use the date the decision was last updated.

## Template

```markdown
# <Short title of solved problem and solution>

- Status: proposed
- Deciders: <people or roles>
- Date: YYYY-MM-DD
- Technical Story/Issue: <issue link or description>
- Tags: <comma-separated tags>

## Context and Problem Statement

<Describe the context and the problem or question.>

## Decision Drivers

- <driver>
- ...

## Considered Options

- <option>
- ...

## Decision Outcome

Chosen option: "<option>", because <justification>.

### Consequences

- Good, because <positive consequence>.
- Bad, because <negative consequence>.

## Pros and Cons of the Options

### <option>

- Good, because ...
- Bad, because ...

## More Information

<Links, notes, and references.>
```
