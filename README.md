# project-planner

DSPy-backed LLM suite for judging the quality of GitHub Projects (v2) backlog items.

## Setup

Requirements: Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then fill in the secrets in .env
```

## Configuration

All settings are read from environment variables, falling back to `.env` in the project root
(environment variables win over `.env`).

| Variable | Default | Purpose |
| --- | --- | --- |
| `GITHUB_PROJECT_TOKEN` | — | Classic PAT with `project` scope; used for Projects (v2) |
| `GITHUB_PROJECT_OWNER` | `Afterstone` | Login owning the project |
| `GITHUB_PROJECT_NUMBER` | `11` | Project (v2) number |
| `GITHUB_REPO_TOKEN` | — | Fine-grained PAT with repo access and `Issues: Read` |
| `GITHUB_REPO` | `Afterstone/project-planner` | Repository used for issue/PR data (`owner/name`) |
| `LLM_PROVIDER` | `openrouter` | `openrouter`, `lmstudio`, or `ollama` |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `LLM_MAX_TOKENS` | `2048` | Max response tokens |
| `OPENROUTER_API_KEY` | — | OpenRouter API key |
| `OPENROUTER_MODEL` | `anthropic/claude-sonnet-5.6` | OpenRouter model id |
| `LMSTUDIO_BASE_URL` | `http://localhost:1234/v1` | LM Studio OpenAI-compatible server |
| `LMSTUDIO_API_KEY` | `lm-studio` | Optional; LM Studio ignores it unless auth is enabled |
| `LMSTUDIO_MODEL` | — | Model id loaded in LM Studio |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama OpenAI-compatible server |
| `OLLAMA_MODEL` | — | Installed Ollama model, e.g. `qwen3:8b` |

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

To switch providers, change `LLM_PROVIDER` and the corresponding model in `.env`.

## Command line

The CLI is built with [Click](https://click.palletsprojects.com/) (`src/project_planner/cli.py`) and exposes two
commands (`check` and `review`). Run `uv run project-planner --help` or `uv run project-planner <command> --help`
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
   suggested rewrite.

The service (`BacklogService` and the structured `ReviewReport` / `ItemReview` dataclasses)
contains no CLI or rendering code, so a future graphical frontend can call the same methods
(`list_backlog_items()`, `review_item()`, `review_backlog(progress=...)`) while the CLI is
just one presentation layer.

Exit codes for `review`: `0` the review completed (even if items need work), `1` a GitHub or
LLM call failed, `2` configuration is missing.
