# Separate synthetic training vertical with SQLite persistence

The generation, grading, selection, experimentation, and triage of synthetic **Project Board Items** is a distinct concern from reviewing and refining **Real Project Board Items**. We build it as a separate vertical: its own backend service interface, its own web sub-app under a separate route namespace, and its own SQLite database managed with SQLModel and Alembic. There is no CLI for this vertical initially; the service interface remains the seam a CLI can later wrap.

## Considered Options

- Extend the existing review and refinement service and dashboard with synthetic data and triage. Rejected because the concerns and data models diverge and the existing interface should stay focused on reviewing and refining real records.
- Store datasets and results as files on disk. Rejected in favour of SQLite as the single system of record so generated items, grades, **Triage** results, **Runs**, and **Experiments** can be queried and related without splitting data across stores.

## Consequences

- The vertical can evolve independently; the existing CLI and dashboard remain untouched.
- SQLite holds all vertical data, including serialized optimized **Triager** artifacts. The schema and migrations anticipate both real and synthetic **Provenance**, though only **Synthetic Project Board Items** are created for now.
