# Experiments resolve splits dynamically over a shared Dataset

Generated and graded synthetic **Project Board Items** live in one shared **Dataset** rather than in named datasets or permanently assigned training, validation, and test splits. Each **Experiment** dynamically selects **Training Examples** from the **Dataset** and resolves its splits using recorded selection criteria, split criteria, and a deterministic seed, storing the resolved item IDs and configuration immutably with its metrics and **Triager** artifact.

## Considered Options

- Permanently assign each item to a training, validation, or test split. Rejected because it locks items into one role and prevents reusing the pool across different **Experiments**.
- Create separate named datasets per **Experiment**. Rejected because it fragments a shared growing pool and adds dataset versioning overhead before it is needed.

## Consequences

- The same **Project Board Item** may appear in different splits across different **Experiments**; metrics are only directly comparable between **Experiments** using the same split.
- Reproducibility depends on storing the resolved split membership, not re-deriving it from changing selection or split code later.
