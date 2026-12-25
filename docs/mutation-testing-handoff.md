# Mutation testing handoff — Critical and High findings

**Date:** 2026-12-25  
**Scope:** Critical and High findings from the current mutation sweep only. Medium (66) and Low (306) findings are intentionally omitted; this document covers **31 of the 403 non-killed findings**.

## Source of truth

- Results read from `mutants/**/*.meta`.
- Sweep totals: **2,339 mutants** — 1,936 killed, **393 survived**, **6 no tests**, **4 timeouts** = **403 findings**.
- This handoff covers:
  - **4 Critical** (all survived)
  - **27 High** (23 survived + 4 timeouts)
- Inspect any finding with:

  ```bash
  uv run mutmut show <full-mutant-name>
  ```

  Mutant names below are shown in full so they can be copied directly into that command.

## Severity definitions used

- **Critical:** An undetected regression breaks a primary CLI or web workflow outright, or runs it without its configured LLM.
- **High:** A regression silently produces wrong review/refinement results, ignores user configuration, or causes an unbounded hang in a normal workflow.

---

## Summary

| Severity | Count | Themes |
|---|---:|---|
| **Critical** | **4** | Broken item query, broken CLI service wiring (2), broken default web factory owner |
| **High** | **27** | Dropped HTTP timeouts (3), streamed-review hang (4), ignored judge rules (6), dropped review/refinement inputs (9), flipped boolean parsing (2), default factory wiring/settings (3) |

| File | Critical | High |
|---|---:|---:|
| `src/project_planner/github/client.py` | 1 | 3 |
| `src/project_planner/service.py` | 2 | 0 |
| `src/project_planner/web/app.py` | 1 | 18 |
| `src/project_planner/quality.py` | 0 | 2 |
| `src/project_planner/refinement.py` | 0 | 4 |

---

# Critical findings

## C1. Board item fetch sends `query=None`

- **Mutant:** `project_planner.github.client.xǁGitHubClientǁ_iter_project_items__mutmut_7`
- **Status:** survived
- **Location:** `src/project_planner/github/client.py`, `_iter_project_items()` (query argument, around line 332)
- **Mutation:** `query=_PROJECT_ITEMS_QUERY` → `query=None`
- **Impact:** Every board item fetch, backlog listing, `/api/board` call, and review has no valid GraphQL item query. Core functionality fails.
- **Why it survived:** Item-fetch tests assert response mapping and pagination variables, but never assert that the POST payload contains the item query itself. The project metadata test only checks that `query` is *some* string.
- **Suggested action:**
  - Assert the `get_project_items()` POST payload query contains the item connection/fragment markers (for example `items(first: $pageSize` and `ProjectItemFields`) on every page.
  - A single assertion in the existing pagination test should kill this mutant.

## C2. `service_from_settings` passes `judge=None`

- **Mutant:** `project_planner.service.x_service_from_settings__mutmut_14`
- **Status:** survived
- **Location:** `src/project_planner/service.py`, `service_from_settings()` (around line 187)
- **Mutation:** `judge` argument to `BacklogService(...)` → `None`
- **Impact:** CLI `review` crashes with `AttributeError` on the first `review_item()` call.
- **Why it survived:** Listing-focused tests never call `review_item()` on the returned service, and judge-construction tests inject a fake judge without checking that it is wired into the service.
- **Suggested action:**
  - Add a test that runs `service_from_settings(...).review_item(...)` with a fake predictor/LM, or asserts the returned service uses the judge created by the factory.

## C3. `service_from_settings` builds the judge with `lm=None`

- **Mutant:** `project_planner.service.x_service_from_settings__mutmut_7`
- **Status:** survived
- **Location:** `src/project_planner/service.py`, `service_from_settings()` (around line 184)
- **Mutation:** `ItemQualityJudge(lm=build_lm(settings), ...)` → `ItemQualityJudge(lm=None, ...)`
- **Impact:** The configured provider/model from `Settings` is ignored. CLI review has no globally configured DSPy LM, so reviews fail instead of using the selected provider.
- **Why it survived:** The existing test only asserts the returned object is a `BacklogService` and checks owner/number; it never invokes a review or inspects the LM passed to the judge.
- **Suggested action:**
  - Stub `build_lm`, capture the `lm` argument given to `ItemQualityJudge`, and assert it is the configured LM.
  - Cover the no-injected-judge path through an actual `review_item()` call.

## C4. Default web service factory sets `owner=None`

- **Mutant:** `project_planner.web.app.x__default_service_factory__mutmut_3`
- **Status:** survived
- **Location:** `src/project_planner/web/app.py`, `_default_service_factory()` (around line 160)
- **Mutation:** `owner=settings.github_project_owner` → `owner=None`
- **Impact:** On the real default app path, `/api/board`, single-item review, and full review stream query GitHub for owner `None` and fail.
- **Why it survived:** The default-factory test exits early on a missing token; other web tests inject a fake service/client that ignores the owner.
- **Suggested action:**
  - Exercise the default factory or `/api/board` with a configured token and fake GitHub client; assert `get_project()` receives the configured owner and project number.
  - Keep the missing-token test, but add a configured-token default-factory test.

---

# High findings

## H1. HTTP timeouts can be dropped (3 mutants)

| Mutant | Status | Location | Mutation |
|---|---|---|---|
| `project_planner.github.client.xǁGitHubClientǁ__init____mutmut_12` | survived | `client.py:209` | `self._timeout = timeout` → `None` |
| `project_planner.github.client.xǁGitHubClientǁgraphql__mutmut_5` | survived | `client.py:234` | `timeout=self._timeout` → `timeout=None` |
| `project_planner.github.client.xǁGitHubClientǁrest_get__mutmut_26` | survived | `client.py:265` | `timeout=self._timeout` → `timeout=None` |

- **Impact:** A stalled GitHub connection can hang a review or check indefinitely.
- **Why it survived:** Existing fake sessions record the `timeout` argument, but no test asserts it is present and non-`None` or equals the configured client timeout.
- **Suggested action:**
  - Assert every `post`/`get` call receives `timeout=20.0` by default.
  - Add a test constructing `GitHubClient(..., timeout=5.0)` and assert both GraphQL and REST calls forward `5.0`.

## H2. Streamed-review worker can hang forever (4 timeouts)

| Mutant | Status | Location | Mutation |
|---|---|---|---|
| `project_planner.web.app.x__review_event_stream__mutmut_4` | **timeout** | `app.py:279-284` | `target=_run_review` → `target=None` |
| `project_planner.web.app.x__review_event_stream__mutmut_5` | **timeout** | `app.py:279-284` | `args=(...)` → `args=None` |
| `project_planner.web.app.x__review_event_stream__mutmut_8` | **timeout** | `app.py:279-284` | `target` argument removed |
| `project_planner.web.app.x__review_event_stream__mutmut_9` | **timeout** | `app.py:279-284` | `args` argument removed |

- **Impact:** The worker thread exits without pushing the `None` queue sentinel, so `_review_event_stream()` blocks forever on `events.get()`. `/api/reviews/stream` never closes.
- **Why it matters:** These manifested as **test timeouts**, not failures, so the regression would hang the suite and the browser stream rather than failing fast.
- **Suggested action:**
  - Consume the SSE stream in a test with an explicit short timeout; assert `start`/`done` or `failed` and that the generator finishes/closes.
  - Assert the worker is created with the review target, the event/cancel arguments, and as a daemon thread.
  - Add coverage for the exception path so a failed worker still emits `failed` and the sentinel.

## H3. Configured judge rules can be silently ignored (6 mutants)

| Mutant | Status | Location | Mutation |
|---|---|---|---|
| `project_planner.web.app.xǁLazyQualityJudgeǁ_get_judge__mutmut_4` | survived | `app.py:118` | `rules = load_rule_set(...)` → `None` |
| `project_planner.web.app.xǁLazyQualityJudgeǁ_get_judge__mutmut_5` | survived | `app.py:118` | `load_rule_set(self._settings.judge_rules_file)` → `load_rule_set(None)` |
| `project_planner.web.app.xǁLazyQualityJudgeǁ_get_judge__mutmut_8` | survived | `app.py:119` | `rules=rules` → `rules=None` |
| `project_planner.web.app.xǁLazyRefinerǁ_get_refiner__mutmut_4` | survived | `app.py:140` | `rules = load_rule_set(...)` → `None` |
| `project_planner.web.app.xǁLazyRefinerǁ_get_refiner__mutmut_5` | survived | `app.py:140` | `load_rule_set(self._settings.judge_rules_file)` → `load_rule_set(None)` |
| `project_planner.web.app.xǁLazyRefinerǁ_get_refiner__mutmut_8` | survived | `app.py:141` | `rules=rules` → `rules=None` |

- **Impact:** Web reviews/refinement can silently switch from the user's configured rule set (`judge_rules.yaml` or `JUDGE_RULES_FILE`) to built-in defaults or the default project file.
- **Why it survived:** Lazy-builder tests inject fake judge/refiner classes whose constructors ignore `rules`; they never inspect the rule set or custom file resolution.
- **Suggested action:**
  - Add a test using a temporary custom rules file in `settings.judge_rules_file`; assert the fake judge/refiner receives that rule set's ids.
  - Assert `load_rule_set` is called with the configured file path (or assert the resulting rules contain a custom rule id).

## H4. Review and refinement inputs can be replaced with `None` (9 mutants)

| Mutant | Status | Location | Mutation |
|---|---|---|---|
| `project_planner.quality.xǁItemQualityJudgeǁjudge__mutmut_4` | survived | `quality.py:136` | explicit-LM branch: `title=title` → `title=None` |
| `project_planner.refinement.xǁItemRefinerǁrefine__mutmut_7` | survived | `refinement.py:274` | explicit-LM branch: `title=title` → `title=None` |
| `project_planner.refinement.xǁItemRefinerǁrefine__mutmut_8` | survived | `refinement.py:274` | explicit-LM branch: `description=description` → `description=None` |
| `project_planner.refinement.xǁItemRefinerǁrefine__mutmut_9` | survived | `refinement.py:274` | explicit-LM branch: `conversation=conversation` → `conversation=None` |
| `project_planner.web.app.xǁLazyQualityJudgeǁjudge__mutmut_1` | survived | `app.py:124` | `title=title` → `title=None` |
| `project_planner.web.app.xǁLazyQualityJudgeǁjudge__mutmut_2` | survived | `app.py:124` | `description=description` → `description=None` |
| `project_planner.web.app.xǁLazyRefinerǁrefine__mutmut_1` | survived | `app.py:152` | `title=title` → `title=None` |
| `project_planner.web.app.xǁLazyRefinerǁrefine__mutmut_2` | survived | `app.py:152` | `description=description` → `description=None` |
| `project_planner.web.app.xǁLazyRefinerǁrefine__mutmut_3` | survived | `app.py:152` | `messages=messages` → `messages=None` |

- **Impact:** The LLM can receive `None` for the item title, description, conversation, or messages while still returning a plausible response. Reviews/refinement become silently wrong; `messages=None` crashes conversation validation.
- **Why it survived:**
  - `ItemQualityJudge.judge` and `ItemRefiner.refine` survivors are on the **explicit-LM branch** (`with dspy.context(lm=self._lm)`). Existing tests call the no-LM predictor path only.
  - Lazy-wrapper tests replace `ItemQualityJudge`/`ItemRefiner` with fakes that ignore their arguments.
- **Suggested action:**
  - Add tests for the explicit-LM path (using a stub LM/context or monkeypatched `dspy.context`) and assert exact forwarded `title`, `description`, `conversation`.
  - Make lazy-wrapper fakes record and assert `title`, `description`, and `messages`; assert `messages=None` is rejected before reaching the refiner.

### H4b. Boolean parsing flips verdicts (2 mutants)

| Mutant | Status | Location | Mutation |
|---|---|---|---|
| `project_planner.quality.x__coerce_bool__mutmut_8` | survived | `quality.py:69` | true strings (`"true"`, `"yes"`, `"1"`) return `False` |
| `project_planner.refinement.x__coerce_bool__mutmut_15` | survived | `refinement.py:152` | false strings (`"false"`, `"no"`, `"0"`) return `True` |

- **Impact:**
  - Quality: a valid yes/true string produces a wrong “needs work” verdict.
  - Refinement: a valid no/false string can set `is_ready=True`, allowing premature readiness/proposed descriptions.
- **Why it survived:** Quality tests only cover `"no"`; refinement tests only cover `"yes"`.
- **Suggested action:**
  - Add a truth-table test for both `_coerce_bool` implementations covering bools and strings `"true"`, `"yes"`, `"1"`, `"false"`, `"no"`, `"0"` (including whitespace/case variants).

## H5. Default web factory wiring/settings gaps (3 mutants)

| Mutant | Status | Location | Mutation |
|---|---|---|---|
| `project_planner.web.app.x__default_service_factory__mutmut_5` | survived | `app.py:162` | `refiner=LazyRefiner(settings)` → `refiner=None` |
| `project_planner.web.app.x__default_service_factory__mutmut_10` | survived | `app.py:157-163` | `refiner=` argument removed |
| `project_planner.web.app.x__default_service_factory__mutmut_11` | survived | `app.py:158` | `project_client_from_settings(settings)` → `project_client_from_settings(None)` |

- **Impact:**
  - `#5`/`#10`: `/api/items/refine` always fails with “Conversational refinement is not configured for this service.”
  - `#11`: `create_app(settings=...)` ignores the supplied settings and builds the project client from process-global settings, bypassing injected configuration/token/board.
- **Why it survived:** The default-factory tests do not exercise refinement, and web tests that need a client either inject a fake factory or monkeypatch the client constructor ignoring the settings argument.
- **Suggested action:**
  - Add a default-factory test with a configured token and a stubbed LLM that calls `/api/items/refine` successfully.
  - Add a test calling `create_app(settings=custom_settings)` with a monkeypatched `project_client_from_settings` that asserts it received `custom_settings`.

---

## Recommended execution order

1. **Critical wiring/fetch tests**
   - [ ] C1: assert GraphQL item query content in `get_project_items()` payload.
   - [ ] C2/C3: test `service_from_settings()` end-to-end and assert the configured LM is passed to the judge.
   - [ ] C4: test the default web factory with configured owner/number/token.
2. **High hang/configuration tests**
   - [ ] H1: assert request timeouts are non-`None` and honor custom `timeout=`.
   - [ ] H2: bounded-time SSE test; assert worker target/args/daemon and stream closure.
   - [ ] H3: custom rules file reaches lazy judge/refiner.
   - [ ] H5: default factory includes refiner and honors supplied settings.
3. **High correctness tests**
   - [ ] H4: assert all review/refinement inputs pass through `Lazy*`, `ItemQualityJudge`, and `ItemRefiner`, especially on the explicit-LM branch.
   - [ ] H4b: full truth table for both boolean parsers.

## Verification after adding tests

- Re-run the relevant pytest files, then the sweep:

  ```bash
  uv run pytest
  uv run mutmut run
  uv run mutmut results
  ```

- Success criterion for this handoff: all 31 Critical/High mutant names listed above become `killed`. The 4 timeout mutants in H2 should fail fast instead of hanging the test runner once a bounded-time stream test exists.
- Medium findings (66) and Low findings (306) remain tracked separately in the full triage; they are not required to close this handoff.
