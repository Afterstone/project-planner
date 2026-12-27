# project-planner

DSPy-backed LLM suite for judging the quality of GitHub Projects (v2) backlog items.

## Setup

Requirements: Python 3.14+, [uv](https://docs.astral.sh/uv/), and [mise](https://mise.jdx.dev/).

```bash
uv sync
mise install --locked   # install tools pinned in mise.toml
cp .env.example .env    # then fill in the secrets in .env
```

The `.env` file is optional: plain environment variables work too. If you use the
[sandbox](#sandbox), keep real keys out of `.env`, because the sandbox can read it.

### Tool versions

Tools that are not Python dependencies are pinned in `mise.toml` and locked in `mise.lock`.
Currently this is `pinact`, which the pre-commit hook and the `Security / pinact` workflow use.

```bash
mise install --locked          # install the pinned tools
mise exec --locked -- pinact --version
mise lock                      # refresh mise.lock after changing mise.toml
```

CI installs the same tools through `.github/actions/setup-mise`.

### Git hooks

Git hooks are managed by [prek](https://github.com/j178/prek) and configured in `.pre-commit-config.yaml`.
Install them once after cloning; pre-commit runs lint, format, type, security, and workflow checks.
Tests run in CI/CD. Hooks that need a tool from `mise.toml` run it through `mise exec --locked`,
so run `mise install --locked` first (mise also installs a missing tool on first use).

```bash
uv run prek install
uv run prek run --all-files   # run every hook manually
```

## Sandbox

[OpenCode](https://opencode.ai) can run in a Docker sandbox defined by `sbxenv.yaml` and
`sbx.Dockerfile`. The sandbox uses [clone mode](https://docs.docker.com/sandboxes-cli/workflows/git/#clone-mode):
the agent works in a private Git clone inside the sandbox, while this repo is mounted read-only at
`/run/sandbox/source`. The sandbox includes [mise](https://mise.jdx.dev/) through the `sbx/mise`
kit, so the tools pinned in `mise.toml` are available inside it too.

### Host setup

Do this once on the host:

1. Clone this repository and install a Docker engine (e.g. OrbStack), the `sbx` CLI, and sign in
   with `sbx login`. If you also develop on the host, complete [Setup](#setup) and
   [Git hooks](#git-hooks).
2. Create the host secrets file outside the repository. It must contain the credentials listed in `./sbxenv.yaml` under "Load secrets":

   ```bash
   mkdir -p ~/.config/opencode/project-planner
   vim ~/.config/opencode/project-planner/.env
   chmod 600 ~/.config/opencode/project-planner/.env
   ```

   Set `GITHUB_PROJECT_TOKEN`, `GITHUB_REPO_TOKEN`, and `OPENROUTER_API_KEY`. The
   `lifecycle.initialize` entry in `sbxenv.yaml` runs `scripts/load-secret.sh` for each secret,
   which stores it in the sandbox's secret store under the placeholder used by `env:`. The
   placeholders in `sbxenv.yaml` are fixed names, not secrets, so the file works for everyone.
3. Commit your work on the host. Clone mode creates the sandbox clone from the host's checked-out
   branch and includes only committed work. Uncommitted and untracked files are not in the clone.
4. Start the sandbox:

   ```bash
   ./sbx.start.sh               # build the image, create the sandbox, and start OpenCode
   ./sbx.shell.sh               # open a shell in the private clone
   ./planner.serve-dev.sh       # serve the web UI with hot reload on http://127.0.0.1:8000
   ./planner.serve-prod.sh      # serve the web UI without hot reload
   ```

The server listens on `0.0.0.0` inside the sandbox, and the port is published on the host's
loopback interface only. Only port 8000 is published, so passing `--port` to either serve script
makes the UI unreachable from the host.

An existing sandbox keeps its old image and workspace mode. After changing `sbx.Dockerfile` or
`workspace.clone`, run `sbx env rm` and then `./sbx.start.sh`. Removal discards anything stored
only in the sandbox, including secrets scoped to it; the next start reloads them from the host
secrets file.

### Workspace

Clone mode is configured by `workspace.clone: true` in `sbxenv.yaml` and is fixed when the
sandbox is created. The clone starts on the branch checked out on the host at that moment; it is
not linked to the host worktree, so the agent cannot change your host files, scripts, or Git
hooks. The host repository remains readable, including ignored files such as `.env`, at
`/run/sandbox/source`; keep real secrets in the host secrets file instead.

To bring host commits made after the sandbox was created into the clone, fetch the read-only host
repository from inside the sandbox:

```bash
git fetch /run/sandbox/source <branch>
git merge FETCH_HEAD
```

The sandbox's settings are under `env:` in `sbxenv.yaml`; recreate the sandbox after changing them.

### Copying changes back to the host

Changes come back through Git, not through the host worktree. Inside the sandbox, create a branch
before editing and commit the work you want to transfer:

```bash
git switch -c feat/my-feature
# edit and test, then commit
git add -A
git commit -m "Describe the change"
```

From the host, while the sandbox is running, fetch the sandbox remote:

```bash
git fetch sandbox-project-planner
git log --oneline --decorate HEAD..sandbox-project-planner/feat/my-feature
git diff HEAD...sandbox-project-planner/feat/my-feature
```

The remote name is `sandbox-<name>` from `sbxenv.yaml`. Integrate the branch or selected files as
usual:

```bash
# Create a new local branch from the sandbox branch
git switch -c feat/my-feature sandbox-project-planner/feat/my-feature

# Or merge it into a branch that already exists on the host
git switch feat/my-feature
git merge sandbox-project-planner/feat/my-feature

# Or copy just specific files back
git checkout sandbox-project-planner/feat/my-feature -- path/to/file
```

`sbx stop` makes the `sandbox-project-planner` remote unavailable until the sandbox starts again,
and `sbx rm` removes both the sandbox and the remote. Fetch or merge anything you need before
removing the sandbox: removal deletes the clone, and uncommitted work in it is lost.

For uncommitted files or generated output that should not be committed, copy them directly while
the sandbox is running:

```bash
sbx cp project-planner:/absolute/path/in/clone/to/file ./destination
```

The sandbox path must be absolute. Future invocations should still commit changes through the
sandbox branch and fetch them with Git.

## Configuration

All settings are read from environment variables, falling back to `.env` in the project root
(environment variables win over `.env`). A missing `.env` is ignored, so deployments can set
environment variables only. A relative `JUDGE_RULES_FILE` or `TRAINING_DATABASE_URL` is resolved from the working directory.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ENVIRONMENT` | `production` | Runtime mode: `development` enables `serve` hot reload, `production` disables it (`dev`/`prod` aliases accepted) |
| `GITHUB_PROJECT_TOKEN` | — | Classic PAT with `project` scope; used for Projects (v2) |
| `GITHUB_PROJECT_OWNER` | `Afterstone` | Login owning the project |
| `GITHUB_PROJECT_NUMBER` | `11` | Project (v2) number |
| `GITHUB_REPO_TOKEN` | — | Fine-grained PAT with repo access and `Issues: Read` |
| `GITHUB_REPO` | `Afterstone/project-planner` | Repository used for issue/PR data (`owner/name`) |
| `JUDGE_RULES_FILE` | `judge_rules.yaml` if present | Optional YAML file defining the LLM judge's rules |
| `TRAINING_DATABASE_URL` | `sqlite:////<project-root>/training.db` (absolute project-root path) | SQLite database for the synthetic training vertical, managed by Alembic |
| `LLM_PROVIDER` | `openrouter` | `openrouter`, `lmstudio`, or `ollama` |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `LLM_MAX_TOKENS` | `2048` | Max response tokens (includes reasoning tokens) |
| `LLM_REASONING_EFFORT` | — | Optional reasoning effort: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`; supported levels depend on the model |
| `OPENROUTER_API_KEY` | — | OpenRouter API key |
| `OPENROUTER_MODEL` | `anthropic/claude-sonnet-5.6` | OpenRouter model id |
| `LMSTUDIO_BASE_URL` | `http://localhost:1234/v1` | LM Studio OpenAI-compatible server |
| `LMSTUDIO_API_KEY` | `lm-studio` | Optional; LM Studio ignores it unless auth is enabled |
| `LMSTUDIO_MODEL` | — | Model id loaded in LM Studio |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama OpenAI-compatible server |
| `OLLAMA_MODEL` | — | Installed Ollama model, e.g. `qwen3:8b` |
| `LLM_STRONG_PROVIDER` | `LLM_PROVIDER` | Optional provider override for the strong role (**Rubric** discovery, **Synthetic Project Board Item** generation, **Grading**) |
| `LLM_STRONG_MODEL` | — | Model id required when building the strong-role client |
| `LLM_STRONG_TEMPERATURE` | `LLM_TEMPERATURE` | Optional temperature override for the strong role |
| `LLM_STRONG_MAX_TOKENS` | `LLM_MAX_TOKENS` | Optional max-token override for the strong role |
| `LLM_STRONG_REASONING_EFFORT` | `LLM_REASONING_EFFORT` | Optional reasoning-effort override for the strong role |
| `LLM_TRIAGER_PROVIDER` | `LLM_PROVIDER` | Optional provider override for the **Triager** role |
| `LLM_TRIAGER_MODEL` | — | Model id required when building the **Triager** role client |
| `LLM_TRIAGER_TEMPERATURE` | `LLM_TEMPERATURE` | Optional temperature override for the **Triager** role |
| `LLM_TRIAGER_MAX_TOKENS` | `LLM_MAX_TOKENS` | Optional max-token override for the **Triager** role |
| `LLM_TRIAGER_REASONING_EFFORT` | `LLM_REASONING_EFFORT` | Optional reasoning-effort override for the **Triager** role |

### GitHub tokens

The setup uses two GitHub credentials, each scoped to what it needs:

- **`GITHUB_PROJECT_TOKEN`** — a **classic PAT** with the `project` scope, used for Projects (v2)
  GraphQL queries. This board (`https://github.com/users/Afterstone/projects/11`) is
  **user-owned**, and GitHub fine-grained PATs cannot access Projects owned by a user account
  (they only work for organization-owned projects with the organization `Projects` permission).
  Add the `repo` scope only if items link to private-repo issues that the repo token cannot read.
- **`GITHUB_REPO_TOKEN`** — a **fine-grained PAT** scoped to the repository, with `Issues: Read`
  (and the implied `Metadata: Read`), used for repository work such as reading issue bodies,
  labels, and comments. Set `GITHUB_REPO` to `owner/name` of the repository.

The GitHub code lives in the `src/project_planner/github/` domain package:

- `models.py` — `ProjectField`, `ProjectInfo`, `ProjectItem`, `RepositoryInfo`, and
  `filter_items_by_status()`.
- `client.py` — `GitHubClient` plus `project_client_from_settings()` (Projects v2 GraphQL)
  and `repo_client_from_settings()` (repository REST calls).
- `errors.py` — `GitHubError`, `GitHubAuthError`, and `GitHubAccessError`.

`GitHubClient.get_project_items()` / `iter_project_items()` read every item on the board,
following pagination and including each item's text description (`body`) from its linked
issue, pull request, or draft issue.

## LLM providers (DSPy)

DSPy is configured in `src/project_planner/llm.py` using its native routes:

- **OpenRouter** — `dspy.LM("openrouter/<OPENROUTER_MODEL>", api_key=...)`
- **Ollama** — `dspy.LM("ollama/<OLLAMA_MODEL>", api_base=OLLAMA_BASE_URL)`
- **LM Studio** — `dspy.LM("openai/<LMSTUDIO_MODEL>", api_base=LMSTUDIO_BASE_URL, model_type="chat")`

To switch providers, change `LLM_PROVIDER` and the corresponding model.

Existing review and refinement use `build_lm()` with this shared configuration. The synthetic
training vertical builds independent clients with `build_role_lm("strong")` and
`build_role_lm("triager")`: each role requires its own `LLM_STRONG_MODEL` or `LLM_TRIAGER_MODEL`,
while provider, generation options, credentials, and base URLs default to the shared settings
above and can be overridden per role via the `LLM_STRONG_*` and `LLM_TRIAGER_*` variables.

`describe_llm()` summarizes the shared configuration, and `describe_llm(role=...)` summarizes a
role without validating or requiring that role to be fully configured: an unset role model renders
as `<unset>`, missing API keys as `api_key=missing`, an unsupported role provider as its raw name,
and an unknown role as a readable message. Descriptions never include secrets; building a role
client with `build_role_lm()` remains strict and reports configuration errors.

## Command line

The CLI is built with [Click](https://click.palletsprojects.com/) (`src/project_planner/cli.py`) and exposes four
commands (`check`, `review`, `rules`, and `serve`). Run `uv run project-planner --help` or `uv run project-planner <command> --help`
for usage details.

## Checking the setup

```bash
uv run project-planner check --offline   # print configuration only
uv run project-planner check             # verify project board + repo tokens and send a tiny LLM prompt
```

`check` reports four lines: the configured board and repositories, then separate results for the
Projects (v2) check, the repository check (including issue access), and the LLM check.

Exit codes for `check`: `0` all checks passed, `1` a live check failed (for example a token
cannot access the board or repo), `2` configuration is missing (no token or no API key).

## Reviewing backlog items

```bash
uv run project-planner review
```

`review` uses the shared application service in `src/project_planner/service.py`:

1. Fetches **every** item from the configured Projects (v2) board (all pages).
2. Filters to items whose `Status` is `Backlog` or `Ready`.
3. Reads each item's text description (issue/PR/draft body).
4. Sends the title and description to the DSPy judge in `src/project_planner/quality.py`,
   which reports whether the item is well written, a 1–5 quality score, feedback, and a
   suggested rewrite. The judge's criteria come from the configurable rules domain described
   below.

The service (`BacklogService` and the structured `ReviewReport` / `ItemReview` dataclasses)
contains no CLI or rendering code, so the browser frontend calls the same methods
(`get_project()`, `list_backlog_items()`, `review_item()`, and `review_backlog(progress=..., on_start=...)`)
while the CLI is just one presentation layer.

The composition seam in `src/project_planner/assembly.py` (`ReviewAssembly`) wires settings into
a `BacklogService`. Both the CLI (`eager=True`, validating the project token, rules, and LLM
configuration before work starts) and the browser frontend (`eager=False`, sharing one lazy
reviewer build across requests) build services through this seam. The quality judge and
conversational refiner are assembled together by `LLMReviewers` in
`src/project_planner/reviewers.py`, which loads one rule snapshot and one DSPy LM and shares both
between the two capabilities.

Exit codes for `review`: `0` the review completed (even if items need work), `1` a GitHub or
LLM call failed, `2` configuration is missing.

## Judge rules

The LLM judge's criteria live in a separate domain package, `src/project_planner/judge_rules/`,
so business rules can be changed without touching the DSPy signature or review code:

- `models.py` — immutable `JudgeRule`, ordered `JudgeRuleSet`, partial `RulePatch` updates, and
  validation errors. Rule sets support safe programmatic changes (`with_rule`, `update`,
  `without_rule`, and `apply([RulePatch(...), ...])`) that return new sets instead of mutating
  shared state.
- `defaults.py` — the built-in rules used when no rules file is present.
- `loader.py` — reads and validates a YAML rules file, reporting file, rule index, and rule id
  context for mistakes (unknown keys, missing fields, duplicate ids, invalid kebab-case ids,
  no enabled rules).
- `rendering.py` — renders enabled rules, in order, into the judge's DSPy instructions.

By default, `judge_rules.yaml` in the project root defines the complete rule set. Edit it
directly to change a rule, toggle it with `enabled: false`, add a new entry under `rules`, or
delete an entry to remove it. Set `JUDGE_RULES_FILE` to use a different file; if no file is
available, the built-in defaults apply. The CLI reads the rules file each time it runs. The
browser server reads it once, on the first review or refinement, and keeps that snapshot until
it is restarted.

```yaml
version: 1

rules:
  - id: clear-problem-or-goal
    title: Problem or goal
    instruction: The item states the problem or goal it addresses.
    enabled: true
```

Inspect the active rules or catch a broken file before reviewing:

```bash
uv run project-planner rules
```

## Browser frontend

```bash
uv run project-planner serve            # http://127.0.0.1:8000
uv run project-planner serve --port 9000
```

`serve` starts a [FastAPI](https://fastapi.tiangolo.com/) server with a dependency-free
HTML/CSS/JavaScript dashboard (no Node build step). Production mode is the default and disables
hot reloading. Enable development mode explicitly with `ENVIRONMENT=development` or `--dev` to
restart the server on Python changes. The page lets you:

- See board metadata and the items currently in `Backlog` and `Ready`.
- Filter by status, verdict (`Needs work`, `Well written`, `Not reviewed`), or free-text search,
  and sort by quality score.
- Review a single item or the whole backlog. Review-all streams results as they arrive and has
  a progress bar and a Stop button.
- Read the verdict, 1–5 score, feedback, and suggested rewrite for each item, and copy a
  suggestion with one click. Once an item has a refinement conversation, its card, the summary
  stats, filters, and score sort use the current 1–10 refinement readiness instead, so the
  dashboard stays in sync with the refined task.
- Click an item (or its **Refine** button) to open a refinement panel. It is a back-and-forth
  conversation with the LLM reviewer: when you open the panel, the assistant starts by summarizing
  what it currently understands about the task from the title and description, then grills you with
  numbered clarifying questions (each with a recommended answer) in rounds before drafting
  anything. Tabs separate the conversation, the open-questions checklist, and the proposed
  description; the compact case status stays visible as you talk, and questions can be ticked off
  to strike them through once they feel answered. A proposed description is only written once the
  questions are settled, and can be copied with one click.

Reviews and refinement conversations are kept in the browser's `localStorage` and are invalidated
automatically when an item's title or description changes. The frontend is read-only: it never
writes suggestions back to GitHub. Reading the board only needs `GITHUB_PROJECT_TOKEN`; the LLM
reviewers are configured lazily on the first review or refinement turn, so a missing LLM key does
not stop you from browsing items.

The web code lives in `src/project_planner/web/`:

- `app.py` — `create_app()` builds the FastAPI app, JSON endpoints, the SSE review stream, and
  mounts the synthetic training sub-app at `/training`.
- `conventions.py` — reusable cross-origin guard, error-envelope handler, backend call error
  mapping, and SSE framing/response helpers for other route namespaces.
- `serialization.py` — converts service dataclasses to JSON and maps backend errors to
  readable error payloads.
- `training_app.py` — `create_training_app()` builds the training vertical's own JSON routes,
  error mapping, and `/training/` static page.
- `training_serialization.py` — converts training domain models to JSON and defines the
  training API's request payloads.
- `training_static/` — the training vertical's own `index.html`, `styles.css`, and `app.js`
  (no shared frontend state with the review dashboard).
- `static/` — `index.html`, `styles.css`, and `app.js`.

API endpoints (interactive docs at `/api/docs`):

| Endpoint | Purpose |
| --- | --- |
| `GET /api/config` | Secret-free summary of the configured board, repo, LLM, and token status |
| `GET /api/board` | Board metadata, review columns, and backlog/Ready items |
| `POST /api/items/review` | Review one item supplied as JSON; returns `{item, assessment}` |
| `POST /api/items/refine` | Continue a refinement conversation, or send `messages: []` to have the assistant open it with an understanding summary; returns `{message, status}` |
| `GET /api/reviews/stream` | Server-Sent Events stream for reviewing the whole backlog |

The refinement endpoint returns the assistant's next `message` and the updated case `status`
(`is_ready`, 1–10 readiness `score`, `open_questions`, and `suggested_description`). `suggested_description`
stays empty while `is_ready` is false so the assistant cannot propose rewritten text before it has
enough information. The refiner lives in `src/project_planner/refinement.py` and uses the same
configurable judge rules as the quality review.

The stream emits `start` (project, columns, items, total), `review` (one item review), `done`
(counts), and `failed` (an error payload) events.

The server has no authentication and uses the configured credentials, so it binds to
`127.0.0.1` by default; only pass `--host 0.0.0.0` on a network you trust. Review endpoints
reject cross-site browser requests (`Sec-Fetch-Site`) so another website cannot spend your
LLM credits through a local server.

## Synthetic training vertical

The synthetic training vertical lives in `src/project_planner/training/` and is served by its
own FastAPI sub-app at `/training/` with its own static page. It shares the HTTP conventions
above (cross-origin guard, error envelopes) but no routes, services, or frontend state with the
review/refinement dashboard, which is unchanged.

The vertical's single SQLite database is initialized and upgraded through Alembic migrations on
first use (`src/project_planner/training/migrations/`). It stores **Project Board Item** records
with a real/synthetic **Provenance** discriminator, target **Quality Profile** scores, generator
model and sampling context metadata, **Rubric Versions**, and their quality dimensions
(descriptors plus 1–10 anchors), plus persisted independent **Grading** results and their
per-dimension scores, feedback, **Format Adherence**, and **Rubric Version** reference, persisted
**Triage** results with their per-dimension scores and feedback, **Rubric Version** reference, and
artifact reference, serialized optimized **Triager** programs stored with **Experiments**, and
persisted **Runs** with status, progress, timestamps, configuration, results, and readable errors.
Set `TRAINING_DATABASE_URL` to use another SQLite file.

`TrainingService` in `training/service.py` is the single application service facade (kept
CLI-ready for later). The training page at `/training/` has **Rubric**, **Generate/grade**,
**Dataset**, and **Triage** views. The **Rubric** view lets you:

- View the active **Rubric Version** and version history.
- Regenerate a new active **Rubric Version** from the current judge rules using the
  strong-role model (`LLM_STRONG_*`).
- Edit quality dimensions, descriptors, and 1–10 anchors and save them as a new immutable
  **Rubric Version**, then activate any **Rubric Version**.
- See readable errors for model, rules, or configuration failures without altering the active
  **Rubric Version**.

The **Generate/grade** view lets you:

- Configure the pluggable **Sampling Strategy**: count, **Item Type** mix (user story, bug,
  incident, change request, issue), topics, and one or more **Quality Profiles** with a 1–10
  target score per active **Rubric** dimension and a derived aggregate target. The initial
  stratified strategy balances targets across **Quality Profile** and **Item Type** and cycles
  topics.
- Start a background generation **Run** with the strong-role model (`LLM_STRONG_*`), watch
  its status and progress stream over Server-Sent Events, and see readable persisted errors
  when a **Run** fails.
- Inspect persisted **Run** history and **Synthetic Project Board Items** after a
  page reload, including target per-dimension scores, aggregate target, **Item Type**,
  **Rubric Version**, generator model, and sampling context in **Provenance** metadata.
- Start an independent grading **Run** over ungraded **Synthetic Project Board Items**. Grading
  fans out one predictor per **Rubric** dimension in parallel against each item's own
  **Rubric Version** with the strong-role model (`LLM_STRONG_*`), stores 1–10 scores,
  feedback, and **Format Adherence**, and reports live progress over Server-Sent Events with
  persisted readable errors.

The **Dataset** view lets you:

- Browse graded **Synthetic Project Board Items** as **Training Examples** in one shared
  **Dataset** (no named datasets or permanent split assignment).
- Filter by **Item Type**, **Rubric Version**, quality band, and target–grade disagreement.
- Compare each item's requested **Quality Profile** with its independent **Grading** result,
  including aggregate target, aggregate grade, per-dimension scores, **Format Adherence**, and
  visible target–grade disagreement.
- Run a pluggable **Selection Strategy** (stratified or random capped) that filters **Format
  Adherence** failures and target–grade disagreements beyond a configurable tolerance, then
  balances and caps **Training Examples** across **Item Type** × aggregate quality band cells
  (default cap: 10 per cell). Each selection run is persisted with its considered and selected
  item IDs, criteria, and deterministic seed, and the selected **Training Examples** are shown
  in the view.
- Create an immutable **Experiment** that dynamically selects from the shared **Dataset** and
  resolves a stratified train/validation/test split (default 70/15/15 with a recorded seed and
  configurable ratios and stratification criteria; the **Experiment** seed seeds the split while
  the selection seed is recorded in the selection criteria). The resolved item IDs, selection
  criteria, split criteria, seed, and optimizer settings are stored immutably on the
  **Experiment**; each optimization **Run** stores its metrics and resulting **Triager** artifact
  with the **Experiment**, and the **Experiment** exposes its latest optimization result. The
  **Dataset** view shows selected **Training Examples**, split membership, and comparability
  between **Experiments** using matching or different splits. Per ADR-0002, an item may appear in
  different splits across different **Experiments**.
- Start a background optimization **Run** for an **Experiment** with a pluggable **Optimizer**
  (GEPA by default, BootstrapFewShot baseline) over the **Experiment**'s train split using the
  **Triager** role model (`LLM_TRIAGER_*`). Progress streams over Server-Sent Events, failure
  states are persisted with readable errors, and the optimized **Triager** program is serialized
  and stored in SQLite with the **Experiment**. Validation and test metrics report per-dimension
  MAE as the primary metric, aggregate rank correlation and **Format Adherence** accuracy as
  diagnostics, and stored textual feedback that is displayed but not automatically scored. The
  comparison view shows metrics, split comparability, artifact metadata, and optimization Run
  status/progress.

The **Triage** view lets you:

- Enter a **Project Board Item**'s title, description, and **Item Type** and evaluate it
  against the active **Rubric Version** with the baseline **Triager** program (which uses the
  **Triager** role model `LLM_TRIAGER_*`), or select an **Experiment**'s optimized **Triager**
  artifact.
- Run one predictor per **Rubric** dimension in parallel and see each dimension's 1–10 score,
  feedback, **Format Adherence** pass/fail when the **Item Type** has an expected writing form
  (such as **User Story**), and the temporary unweighted aggregate score.
- Persist each **Triage** result with its **Rubric Version** and selected artifact reference,
  then reload the history after a page refresh, with readable errors for missing rubric,
  artifact, or configuration problems. A single persisted result is also available from
  `GET /training/api/triage/{id}`.

Training API endpoints (mounted under `/training`):

| Endpoint | Purpose |
| --- | --- |
| `GET /training/api/rubric` | Active **Rubric Version** plus version history |
| `POST /training/api/rubric/derive` | Derive a new active **Rubric Version** from the current judge rules |
| `POST /training/api/rubric/versions` | Save edited dimensions as a new immutable **Rubric Version** |
| `POST /training/api/rubric/versions/{id}/activate` | Make a **Rubric Version** active |
| `GET /training/api/triage` | Persisted **Triage** history |
| `GET /training/api/triage/artifacts` | Selectable baseline and optimized **Triager** artifacts |
| `POST /training/api/triage` | Evaluate a **Project Board Item** against the active **Rubric Version** with the selected artifact and persist the **Triage** |
| `GET /training/api/triage/{id}` | Retrieve one persisted **Triage** result |
| `GET /training/api/generation` | Persisted generation **Runs** and **Synthetic Project Board Items** |
| `POST /training/api/generation/runs` | Configure sampling and start a background generation **Run** |
| `GET /training/api/generation/runs/{id}` | Retrieve a persisted generation **Run** and its **Synthetic Project Board Items** |
| `GET /training/api/generation/runs/{id}/stream` | Server-Sent Events stream of generation **Run** progress (`progress`, `done`, `failed`) |
| `GET /training/api/grading` | Persisted grading **Runs** and ungraded **Synthetic Project Board Items** |
| `POST /training/api/grading/runs` | Start a background grading **Run** over ungraded **Synthetic Project Board Items** |
| `GET /training/api/grading/runs/{id}` | Retrieve a persisted grading **Run** and its **Grading** results |
| `GET /training/api/grading/runs/{id}/stream` | Server-Sent Events stream of grading **Run** progress (`progress`, `done`, `failed`) |
| `GET /training/api/dataset` | Browse graded **Training Examples** with optional `item_type`, `rubric_version_id`, `quality_band`, and `disagreement` filters |
| `GET /training/api/selection-runs` | List persisted selection runs |
| `POST /training/api/selection-runs` | Run the **Selection Strategy** over the shared **Dataset** and persist it |
| `GET /training/api/selection-runs/{id}` | Retrieve one persisted selection run |
| `GET /training/api/selection-runs/{id}/examples` | Retrieve the selected **Training Examples** for one persisted selection run |
| `GET /training/api/experiments` | List immutable **Experiments** with resolved split membership |
| `POST /training/api/experiments` | Dynamically select, resolve a stratified split, and persist an **Experiment** |
| `GET /training/api/experiments/{id}` | Retrieve one persisted **Experiment** |
| `GET /training/api/experiments/{id}/examples` | Retrieve the selected **Training Examples** resolved into one **Experiment**, including split membership |
| `GET /training/api/experiments/{id}/artifact` | Retrieve one **Experiment**'s serialized optimized **Triager** artifact metadata and program |
| `GET /training/api/optimization-runs` | List persisted optimization **Runs**, optionally filtered by `experiment_id` |
| `POST /training/api/experiments/{id}/optimization-runs` | Start a background optimization **Run** for an **Experiment** |
| `GET /training/api/optimization-runs/{id}` | Retrieve one persisted optimization **Run** with metrics and artifact metadata |
| `GET /training/api/optimization-runs/{id}/stream` | Server-Sent Events stream of optimization **Run** progress (`progress`, `done`, `failed`) |
