# project-planner

A project board workflow for writing, refining, and evaluating project board items from Backlog through Done.

## Language

**Project Board Item**:
Anything that can appear on a project board, such as an issue, pull request, or draft. A **Project Board Item** has a **Workflow State**, a **Provenance**, a quality, and a text description.
_Avoid_: item, ticket, task, card, PBI

**Workflow State**:
The column a **Project Board Item** currently occupies on the board, such as Backlog, Ready, Doing, Review, or Done. The set of states is open and may grow.
_Avoid_: column (bare), status (bare)

**User Story**:
A writing form for a **Project Board Item** description that includes "As a [user], I want [goal] so that [reason]", optionally with additional information. It describes how the text is written, not its **Workflow State** or quality.
_Avoid_: story (bare), ticket

**Quality**:
How well a **Project Board Item** communicates its problem, expected behaviour, and scope. Quality is independent of **Workflow State**, provenance, and **Format Adherence**.
_Avoid_: maturity

**Format Adherence**:
A pass/fail diagnostic of whether a **Project Board Item** description uses the writing form expected for its **Item Type**, such as the **User Story** form for a user story. It is separate from **Quality**.
_Avoid_: quality, format score

**Item Type**:
The kind of **Project Board Item**, such as a user story, bug, incident, change request, or issue. A user story item type is expected to use the **User Story** writing form.
_Avoid_: story type

**Quality Profile**:
The generation target for a **Synthetic Project Board Item**: a 1–10 target score for each **Rubric** dimension, with an aggregate target derived from them.
_Avoid_: slider, scorecard

**Quality Band**:
A coarse bucket derived from a **Grading** aggregate score: low (below 4), medium (4 to below 8), or high (8 to 10), used to browse and filter the **Dataset**.
_Avoid_: score tier, quality level

**Sampling Strategy**:
The rule that chooses the targets for generating **Synthetic Project Board Items**, such as a **Quality Profile**, **Item Type**, and topic.
_Avoid_: generation strategy, generator

**Dataset**:
The shared pool of graded **Training Examples** available for training and evaluation.
_Avoid_: data store, corpus

**Experiment**:
A reproducible training or evaluation configuration over the **Dataset**: selection criteria, dynamic split criteria and seed, and optimizer settings. It stores the resolved training, validation, and test item sets, metrics, and resulting **Triager** artifact.
_Avoid_: training run, split

**Run**:
A background execution of a pipeline operation, such as generation, grading, or an **Experiment**, with persisted status and progress.
_Avoid_: job, task

**Selection Strategy**:
The rule that chooses and balances graded **Project Board Items** to become **Training Examples** for optimizing a model.
_Avoid_: filter, rejection sampling (as the concept name)

**Rubric**:
A reasoned description of what makes a **Project Board Item** high quality, expressed as quality dimensions with descriptors and anchors for each quality level. It is derived from and aligned with the judge rules.
_Avoid_: judge rules, criteria (bare)

**Rubric Version**:
An immutable snapshot of a **Rubric**. **Synthetic Project Board Items**, grades, and triage results reference the **Rubric Version** they were produced with.
_Avoid_: rubric (when version matters)

**Grading**:
The strong model's evaluation of a **Project Board Item** against a **Rubric Version**, producing a 1–10 score and feedback for each **Rubric** dimension and a **Format Adherence** diagnostic. It supplies the label for a **Training Example**.
_Avoid_: triage, assessment (bare)

**Target–grade disagreement**:
When a **Synthetic Project Board Item**'s independent **Grading** aggregate differs from its requested **Quality Profile** aggregate target by more than a tolerance (default 1.0), shown and filterable in the **Dataset**.
_Avoid_: drift, mismatch

**LLM Role**:
A named model configuration used by the synthetic training vertical: the strong role for **Rubric** discovery, **Synthetic Project Board Item** generation, and **Grading**, and the **Triager** role for **Triage**. Existing review and refinement use the shared default LLM configuration instead.
_Avoid_: model slot, agent

**Triager**:
A lightweight model that evaluates a **Project Board Item** against the **Rubric**, returning a score per **Rubric** dimension and textual feedback.
_Avoid_: ranker, classifier, lightweight judge

**Triage**:
The result of a **Triager** evaluating a **Project Board Item**: a 1–10 score for each **Rubric** dimension, textual feedback, and a **Format Adherence** diagnostic when the **Item Type** has an expected form. An aggregate score and triage bands may be derived from the dimension scores and calibrated later.
_Avoid_: assessment (bare)

**Provenance**:
Whether a **Project Board Item** originated from GitHub (real) or was generated by a model (synthetic).
_Avoid_: origin, source, prominence

**Real Project Board Item**:
A **Project Board Item** whose **Provenance** is real: its title and description originate from GitHub rather than being generated.
_Avoid_: real item, actual story

**Synthetic Project Board Item**:
A **Project Board Item** whose **Provenance** is synthetic: its title and description are generated by a model, regardless of how it is used. It may be used as training data, a test fixture, or placeholder text.
_Avoid_: synthetic story, fake item, generated item

**Training Example**:
A **Project Board Item** paired with an evaluation, such as a label or score, used to optimize or evaluate a model. It may be a **Real Project Board Item** or a **Synthetic Project Board Item**.
_Avoid_: training story, training data (as singular)
