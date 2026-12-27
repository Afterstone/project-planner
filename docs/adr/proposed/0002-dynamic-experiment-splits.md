# Experiments resolve splits dynamically over a shared Dataset

- Status: proposed
- Deciders: project maintainers
- Date: 2026-12-26
- Technical Story/Issue: #19
- Tags: architecture, experimentation, dataset

## Context and Problem Statement

Generated and graded synthetic **Project Board Items** accumulate in one shared **Dataset**. We need to decide whether items are permanently assigned to training, validation, and test splits or whether each **Experiment** resolves its own selection and splits dynamically.

## Decision Drivers

- Reuse the growing pool of **Training Examples** across multiple **Experiments**.
- Support different selection and split criteria without permanently locking an item into one role.
- Keep **Experiments** reproducible after selection and split code changes.
- Avoid dataset versioning overhead before it is needed.

## Considered Options

- **Experiments** resolve splits dynamically over a shared **Dataset**
- Permanently assign each item to a training, validation, or test split
- Create separate named datasets per **Experiment**

## Decision Outcome

Chosen option: "**Experiments** resolve splits dynamically over a shared **Dataset**", because it keeps the pool reusable while preserving reproducibility by storing each **Experiment**'s resolved membership and configuration.

Each **Experiment** records its selection criteria, split criteria, deterministic seed, resolved train/validation/test item IDs, and optimizer settings immutably. Each optimization **Run** records its metrics and resulting **Triager** artifact immutably with the **Experiment**, and the **Experiment** exposes its latest optimization result.

### Consequences

- Good, because the same shared **Dataset** supports many selection and split experiments.
- Good, because old **Experiments** remain reproducible from their stored resolved memberships and configuration.
- Bad, because the same item may appear in different splits across different **Experiments**.
- Bad, because metrics are only directly comparable between **Experiments** using the same split, so the UI must make comparability visible.

## Pros and Cons of the Options

### Experiments resolve splits dynamically over a shared Dataset

- Good, because items remain reusable for future selection and split strategies.
- Good, because no separate dataset copies are needed for each experiment.
- Bad, because split reproducibility depends on persisting the resolved membership rather than re-deriving it later.

### Permanently assign each item to a training, validation, or test split

- Good, because split membership is simple and stable across all experiments.
- Bad, because an item is locked into one role, preventing reuse for different experimental designs.
- Bad, because adding new data or changing stratification would be awkward.

### Create separate named datasets per Experiment

- Good, because each experiment has an explicit, isolated snapshot.
- Bad, because it fragments a shared growing pool and adds dataset versioning overhead before it is needed.

## More Information

Tracked by spec issue #19. Domain vocabulary is defined in `docs/GLOSSARY.md`; this decision relates to ADR-0001.
