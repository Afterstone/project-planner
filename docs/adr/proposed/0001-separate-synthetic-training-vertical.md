# Separate synthetic training vertical with SQLite persistence

- Status: proposed
- Deciders: project maintainers
- Date: 2026-12-26
- Technical Story/Issue: #19
- Tags: architecture, persistence

## Context and Problem Statement

The project currently reviews and refines **Real Project Board Items** using one configured strong model. We want to generate **Synthetic Project Board Items**, grade them with a strong model, curate a **Dataset**, run **Experiments** to optimize a lightweight **Triager**, and expose **Triage**. Should this capability live inside the existing review and refinement vertical or as a separate vertical, and where should its data live?

## Decision Drivers

- Keep the existing review and refinement workflows and dashboard focused and behaviorally unchanged.
- Provide visual feedback through a web interface early, while keeping a backend service interface reusable for a future CLI.
- Keep **Synthetic Project Board Items**, grades, triages, runs, experiments, and artifacts queryable and relatable.
- Anticipate both real and synthetic **Provenance** in the storage model.
- Ship without introducing external infrastructure or splitting data across multiple stores.

## Considered Options

- Separate vertical with SQLite persistence
- Extend the existing review and refinement service and dashboard
- Separate vertical with files on disk

## Decision Outcome

Chosen option: "Separate vertical with SQLite persistence", because it isolates the new training concerns while providing a single queryable system of record and a service seam that a CLI can later wrap.

### Consequences

- Good, because the existing CLI and dashboard behavior remains unchanged and the vertical can evolve independently.
- Good, because SQLite keeps **Synthetic Project Board Items**, grades, triages, runs, experiments, and serialized **Triager** artifacts in one place with migrations.
- Good, because the service interface remains the contract a later CLI can wrap.
- Bad, because the vertical must add its own web sub-app plumbing (route namespace, static page, error handling, run progress streaming), even where shared HTTP conventions are reused.
- Bad, because storing all records and serialized artifacts in SQLite may need revisiting if data volume grows substantially.

## Pros and Cons of the Options

### Separate vertical with SQLite persistence

- Good, because concerns and data models stay separated from reviewing and refining real items.
- Good, because records can be queried, filtered, and related without splitting data across stores.
- Bad, because it introduces a database schema and migration lifecycle.

### Extend the existing review and refinement service and dashboard

- Good, because it reuses the existing service and UI infrastructure.
- Bad, because synthetic generation, experiments, and triage have different workflows and data needs from reviewing and refining real items.
- Bad, because it risks disrupting the existing dashboard and coupling two concerns that should evolve independently.

### Separate vertical with files on disk

- Good, because files are simple, portable, and easy to inspect or diff.
- Bad, because querying and relating **Synthetic Project Board Items**, grades, triages, runs, and experiments becomes cumbersome.
- Bad, because data would be split across files and relational storage as the vertical grows.

## More Information

Tracked by spec issue #19. Domain vocabulary is defined in `docs/GLOSSARY.md`.

**Amendment (issue #21):** the existing dashboard's routes, payloads, and behavior remain unchanged, but the reusable HTTP conventions (cross-origin guard, error envelope, SSE framing) were extracted into `src/project_planner/web/conventions.py` so the new vertical can reuse them without sharing routes, UI state, or services.
