# Failure-Driven Guardrails — Framework-Agnostic SDK
## Build Spec for Claude Code

## 0. Context (read before starting)

This project already exists as a plugin for the Hermes agent framework (Nous Research), tested with DeepSeek as the underlying model. It addresses three failure modes observed in production agent loops:

1. **Regression** — agent repeats a technique/action that already failed earlier in the same run (or a similar past run).
2. **No self-verification** — agent produces output/takes action without checking it against the original goal before committing.
3. **Goal drift** — over long contexts, the agent's effective objective slowly diverges from the original task.

The goal of this spec is to **generalize the existing Hermes-specific logic into a framework-agnostic core + thin adapters**, so it can sit in front of LangGraph, CrewAI, AutoGen/AG2, or Hermes without rewriting the core logic each time.

**IMPORTANT — audit before coding:** Agent frameworks change fast (LangGraph, CrewAI, AutoGen all shipped breaking changes in the last 2 quarters). Before writing any adapter:
- Fetch and read the current source/docs of the target framework's callback/middleware/hook system.
- Do NOT rely on training-data knowledge of framework internals — APIs like `on_tool_start`, `AgentExecutor` callbacks, or CrewAI's `task_callback` may have changed or been renamed.
- Confirm hook signatures against the installed package version (`pip show <package>` and read the actual source in site-packages) before writing adapter code.

## 1. Architecture Overview

```
┌─────────────────────────────────────────────┐
│              Core Engine (pure Python,       │
│              zero framework dependencies)    │
│                                               │
│  ┌─────────────────┐  ┌───────────────────┐  │
│  │ FailureMemory    │  │ SelfVerification  │  │
│  │ Store            │  │ Hook              │  │
│  └─────────────────┘  └───────────────────┘  │
│  ┌─────────────────┐                         │
│  │ GoalDriftDetector│                         │
│  └─────────────────┘                         │
└───────────────┬───────────────────────────────┘
                │  implements Adapter Protocol
        ┌───────┼────────┬────────────┬─────────┐
        ▼       ▼        ▼            ▼         ▼
    HermesAdapter  LangGraphAdapter  CrewAIAdapter  AutoGenAdapter
```

Core engine never imports a specific agent framework. Adapters translate framework-specific hook/callback events into calls on the core engine, and translate core engine interventions (block, warn, inject-message) back into whatever the framework expects.

## 2. Directory Structure

```
guardrails/
  core/
    __init__.py
    failure_memory.py       # FailureMemoryStore
    self_verification.py    # SelfVerificationHook
    goal_drift.py           # GoalDriftDetector
    schemas.py               # pydantic models shared across core
    embeddings.py            # embedding provider abstraction
  adapters/
    base.py                  # AdapterProtocol (abstract contract)
    hermes_adapter.py
    langgraph_adapter.py
    crewai_adapter.py
    autogen_adapter.py
  eval/
    scenarios/                # synthetic failure-loop test cases
    run_eval.py
  tests/
  pyproject.toml
  README.md
```

## 3. Core Components — Detailed Spec

### 3.1 `FailureMemoryStore`

Purpose: record failed actions and flag when the agent is about to repeat one.

Schema (pydantic):
```python
class FailureRecord(BaseModel):
    id: str
    action_summary: str          # short natural-language description of the action
    context_hash: str            # hash of surrounding task context, for exact-match lookups
    embedding: list[float]        # vector of action_summary + failure_reason
    failure_reason: str
    task_id: str                  # run/session identifier
    timestamp: datetime
    retry_count: int = 0
```

API:
```python
class FailureMemoryStore:
    def record_failure(self, action_summary: str, failure_reason: str, task_id: str, context: str) -> FailureRecord: ...
    def check_before_action(self, proposed_action: str, task_id: str, similarity_threshold: float = 0.82) -> list[FailureRecord]:
        """Returns past failures similar enough to the proposed action. Empty list = safe to proceed."""
    def scope(self, task_id: str | None) -> "FailureMemoryStore":
        """Return a view scoped to one task/session, or global if None."""
```

Storage: local vector store, no external service dependency by default. Use `chromadb` (persistent, local, no server required) as the default backend, but keep it behind an interface (`VectorBackend` protocol) so a hosted backend (e.g. Qdrant) can be swapped in later without touching core logic.

Embeddings: default to a local `sentence-transformers` model (e.g. `all-MiniLM-L6-v2`) to avoid per-call API cost and latency on every single action check. Make the embedding provider swappable via `embeddings.py` so a hosted embedding API can be plugged in for higher accuracy if the user opts in.

### 3.2 `SelfVerificationHook`

Purpose: force an explicit checkpoint before the agent commits to a final answer or a side-effecting tool call.

Behavior:
- Triggered before: (a) final response to user, (b) any tool call tagged as side-effecting (file write, external API call, purchase, send).
- Sends a short verification prompt to the model (can be the same model or a cheaper one) asking it to restate the original goal, state how the proposed output/action serves it, and give a confidence score 0-1.
- If confidence < configurable threshold (default 0.6), the hook returns an intervention: either re-prompt the agent with the concern, or block and escalate to a human-in-the-loop callback if one is registered.

API:
```python
class SelfVerificationHook:
    def verify(self, original_goal: str, proposed_output: str, model_fn: Callable[[str], str]) -> VerificationResult: ...

class VerificationResult(BaseModel):
    confidence: float
    reasoning: str
    should_block: bool
```

`model_fn` is injected by the adapter — the core never calls a specific LLM SDK directly. This keeps the core provider-agnostic (works with DeepSeek via Hermes, or Claude/GPT via other adapters).

### 3.3 `GoalDriftDetector`

Purpose: catch slow divergence from the original task over long contexts.

Behavior:
- Every N steps (configurable, default 5) or every K tokens of context growth, compute similarity between an embedding of the original task statement and an embedding of a rolling summary of the last few steps.
- If similarity drops below threshold (default 0.55, tune empirically), raise a `DriftWarning` with a diff-style explanation (what the original goal was vs. what recent actions suggest the agent is now optimizing for).
- Do not auto-block on drift alone (false positive risk is high) — surface it as an injectable system message the adapter can choose to insert into context, or a callback the host app can log/alert on.

API:
```python
class GoalDriftDetector:
    def check(self, original_task: str, recent_steps_summary: str) -> DriftResult | None: ...

class DriftResult(BaseModel):
    similarity: float
    explanation: str
```

## 4. Adapter Contract

```python
class AdapterProtocol(Protocol):
    def on_action_proposed(self, action: str, context: dict) -> InterventionDecision: ...
    def on_action_failed(self, action: str, error: str, context: dict) -> None: ...
    def on_response_ready(self, response: str, context: dict) -> InterventionDecision: ...
    def on_step(self, step_index: int, context: dict) -> InterventionDecision | None: ...
```

Each adapter's job: map the target framework's actual hook/callback system onto these four methods. Nothing else. All guardrail logic stays in core.

## 5. Build Phases (do these in order, do not skip the audit step in each phase)

**Phase 0 — Audit**
- Read current Hermes plugin source (existing repo) to extract the logic to be generalized.
- Confirm current Hermes hook API hasn't changed since the plugin was written.

**Phase 1 — Core engine**
- Implement `failure_memory.py`, `self_verification.py`, `goal_drift.py`, `schemas.py`, `embeddings.py`.
- Unit tests for each, with no framework dependency at all (mock `model_fn`).

**Phase 2 — Port Hermes adapter**
- Reimplement existing plugin behavior on top of `AdapterProtocol`, verify parity with the original plugin via existing test cases.

**Phase 3 — One new adapter (pick LangGraph first — largest install base)**
- Audit LangGraph's current callback system (`BaseCallbackHandler` or newer graph-level hooks — verify against installed version).
- Implement `langgraph_adapter.py`.

**Phase 4 — Eval harness**
- Build `eval/scenarios/`: synthetic multi-step agent runs that deliberately induce each of the 3 failure modes (repeat a failed API call, produce output ignoring the stated goal, slowly drift over 20+ steps).
- `run_eval.py` runs these with guardrails on/off and reports catch rate + false-positive rate.

**Phase 5 — Packaging & docs**
- `pyproject.toml`, publish-ready package structure.
- README with quick-start for each adapter.
- Note in README: this is framework-agnostic; Hermes adapter is the reference implementation.

## 6. Non-goals (explicitly out of scope for this spec)

- No permissions/access-control layer (that's the "agent control plane" category — different product, crowded market, not what this solves).
- No hosted dashboard/UI in this phase — library-first, headless.
- No multi-agent coordination logic — this guards a single agent's decision loop, not inter-agent orchestration.

## 7. Deliverable checklist

- [ ] Core engine, framework-independent, fully unit-tested
- [ ] Hermes adapter at parity with existing plugin
- [ ] One additional adapter (LangGraph) working on a real example agent
- [ ] Eval harness with quantified catch-rate numbers
- [ ] README + quick-start
