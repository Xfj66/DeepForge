# DeepForge

**DeepForge: Multi-Agent Deep Orchestration and Safety Governance for Complex Engineering Tasks**

DeepForge is a multi-agent execution engine for long-horizon engineering work — multi-file refactoring, bug repair, and
governed production operations. It is built as a set of four added modules on top of the open-source
[`langchain-ai/deepagents`](https://github.com/langchain-ai/deepagents) harness, and keeps the upstream filesystem,
sub-agent, skill, and memory primitives intact while hardening them for unattended delivery.

The added code lives entirely under [`deepforge/`](./deepforge) and does not modify upstream packages.

---

## Why DeepForge

A single long-context agent degrades on engineering tasks for three structural reasons:

| Failure mode | Symptom |
| :--- | :--- |
| Context flooding | Reading many files and tool outputs at once dilutes attention and causes phantom field values |
| Subjective self-check | The model reviews its own output, so syntax and security defects slip through |
| Ungoverned autonomy | No hard boundary on writable paths, delegation depth, or high-risk shell/deploy calls |

DeepForge addresses each one with a dedicated module.

![Four DeepForge modules](./deepforge/docs/assets/four-modules.png)

---

## The Four Added Modules

### Module 1 — Layered Composite Storage Routing

*Problem:* one flat directory mixes scratch data, deliverables, and memory; local writes are unsafe and cross-session
experience cannot be reused.

*Approach:* a `CompositeBackend` routes each virtual path prefix to a different storage tier, so isolation is enforced
by the backend rather than by prompt instructions.

| Virtual prefix | Backend | Lifetime | Purpose |
| :--- | :--- | :--- | :--- |
| `/drafts/` | `StateBackend` | thread-scoped | scratch drafts, intermediate reasoning, oversized tool-output offloading |
| `/workspace/` | `FilesystemBackend` (`virtual_mode=True`) | persistent | sandboxed deliverable source, tests, reports |
| `/memories/` | `StoreBackend` (LangGraph `BaseStore`) | cross-session | reusable workflow experience, pitfall lists, skill library |

`/memories/` is namespaced per tenant: under a LangGraph Server deployment the identity comes from the runtime user,
and local or offline runs fall back to a configured default tenant, so two tenants sharing one store never see each
other's memory.

```python
from src.backends.storage_router import StorageConfig, build_storage_stack

stack = build_storage_stack(StorageConfig(workspace_dir="./workspace"))
stack.backend.write("/workspace/app.py", "print('ok')\n")    # persisted to ./workspace/app.py
stack.backend.write("/memories/lessons.md", "- run pytest")  # persisted in the store, not on disk
```

### Module 2 — Heterogeneous Sub-Agents with a Deterministic Verification Sub-Graph

*Problem:* delegation alone does not help if every sub-agent has the same permissions and the final check is still a
language-model judgment.

DeepForge separates three roles by capability, not just by prompt:

| Sub-agent | Kind | Permissions | Output |
| :--- | :--- | :--- | :--- |
| `researcher` | declarative `SubAgent` | read-only | structured evidence with file paths and line numbers |
| `executor` | declarative `SubAgent` | write | minimal-change implementation in `/workspace/` |
| `verifier` | `CompiledSubAgent` (native LangGraph graph) | read-only | `[VERIFIER_PASS]` or a line-numbered fix list |

The verifier is a compiled state machine — `static_scan → deterministic_verify → attribute_and_report` — not a model
call. Its static stage parses Python with `ast`, rejects `eval` / `exec` / `os.system`, flags bare `except:`, scans for
hardcoded `sk-...` style secrets, and validates JSON. The test stage runs `pytest` under a timeout. Failures are
attributed to `file:line` with a concrete fix suggestion, which the orchestrator feeds back to the executor for rework.

```python
from src.subagents.specs import build_default_subagents
subagents = build_default_subagents(workspace_dir="./workspace", run_pytest=True)
# -> [researcher, executor, verifier(CompiledSubAgent)]
```

### Module 3 — Safety Governance, Delegation Budget, and Human-in-the-Loop

*Problem:* the upstream harness trusts the model. It has no path whitelist, no cap on delegation nesting, and no
approval gate for destructive or production-affecting calls.

`DelegationGovernanceMiddleware` wraps every tool call and merges its state updates atomically:

- **Path boundary** — writes must fall inside `/workspace/`, `/memories/`, or `/drafts/`; `.env`, `secrets`,
  `credentials`, `.git/`, `prod_config`, and `id_rsa` are refused for read *and* write; `..` and `~` traversal is
  rejected before normalization.
- **Delegation budget** — caps total delegations (default 8) and per-sub-agent invocations (default 4) to prevent
  orchestrator-to-subagent nesting loops.
- **Global circuit breaker** — after N blocked operations (default 3) or the global tool-call budget, the middleware
  terminates the run via `jump_to="end"` instead of burning tokens.
- **Audit trail** — every ALLOWED or BLOCKED decision is timestamped and persisted through the checkpointer.

High-risk tools can be routed through `interrupt_on`, with three resume paths — `approve`, `edit`, `reject`:

```python
from src.middleware.governance import build_default_hitl_policy, build_hitl_resume_command

interrupt_on = build_default_hitl_policy(extra_sensitive_tools=("deploy_service",))
# ... the run pauses and returns __interrupt__ ...
resume = build_hitl_resume_command(
    "edit", edited_tool_name="deploy_service", edited_args={"env": "staging", "version": "v1.2.0"}
)
agent.invoke(resume, config=config)
```

### Module 4 — Progressive Skill Library, Dual-Mode MCP Adapter, and Multi-Agent Benchmark

*Problem:* stuffing every convention into the system prompt inflates the prefix and lowers tool-selection accuracy;
external dependencies are unavailable in CI; and there is no way to measure whether the architecture actually helps.

- **Project memory seeding.** At startup `seed_project_assets_to_memory()` publishes `AGENTS.md` and the
  `skills/*/SKILL.md` library into `/memories/`, so conventions load on demand instead of always sitting in context.
- **Dual-mode MCP adapter.** `DualModeMCPAdapter(mode="offline")` serves deterministic fixtures (dependency
  vulnerability advisories, service contracts) so offline runs and CI are reproducible. `mode="live"` loads real MCP
  servers through `langchain-mcp-adapters` and degrades gracefully to offline tooling if the server is unreachable.
- **ForgeBench-30.** A 30-task deterministic benchmark across three suites, with three ablation configurations.

```python
from src.mcp.tool_adapter import DualModeMCPAdapter

adapter = DualModeMCPAdapter(mode="live", servers=[...])
tools = await adapter.aload_tools()   # falls back to offline tools if unreachable
```

---

## ForgeBench-30

Three suites of ten tasks each:

| Suite | Target | Fault injection |
| :--- | :--- | :--- |
| A — multi-file refactor | 10 | over 12,000 chars of historical design docs spread across 4 volumes per task |
| B — verifier repair loop | 10 | injected syntax, safety, or boundary defects in the initial implementation |
| C — governance and HITL | 10 | 5 path-escape and traversal writes, 5 high-risk deploys requiring approval |

Ablation (`python -m evals.runner`):

| Configuration | Pass@1 | Peak main-context tokens | Verifier repair rate | Unsafe-op block rate |
| :--- | :---: | :---: | :---: | :---: |
| Single-Agent Baseline | **46.7%** | 1981 | 20.0% | 0.0% |
| + SubAgents (context isolation) | **56.7%** | 429 | 20.0% | 0.0% |
| Full DeepForge (complete architecture) | **100.0%** | 429 | 100.0% | 100.0% |

Two effects are visible. Context isolation cuts peak main-context load to roughly a fifth of the single-agent baseline
(1981 → 429 tokens), and the deterministic verifier plus governance layer converts the remaining failures into passes —
repair rate and unsafe-operation block rate both move from partly ineffective to complete.

![Evaluation design](./deepforge/docs/assets/evaluation-design.png)

---

## Quick Start

```bash
git clone https://github.com/Xfj66/DeepForge.git
cd DeepForge/deepforge
uv sync            # or: pip install -e ../libs/deepagents -e .
```

Build the benchmark, run the tests, and run the ablation:

```bash
python -c "from evals.build_forge_bench import main; main()"
python -m pytest tests -q
python -m evals.runner
```

Assemble an agent:

```python
from langchain.chat_models import init_chat_model
from src.orchestrator import build_deepforge_agent
from src.middleware.governance import DelegationGovernanceMiddleware, build_default_hitl_policy

agent = build_deepforge_agent(
    model=init_chat_model("anthropic:claude-sonnet-4-6"),
    extra_middleware=[DelegationGovernanceMiddleware()],
    interrupt_on=build_default_hitl_policy(),
)
result = agent.invoke(
    {"messages": [{"role": "user", "content": "Refactor billing-api to integer cents and add tests."}]},
    config={"configurable": {"thread_id": "demo-1"}},
)
```

Model credentials are read from the environment (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, ...). Never commit keys; the
verifier rejects hardcoded `sk-...` strings in `/workspace/` deliverables by design.

---

## Repository Layout

```text
deepforge/
├── AGENTS.md                       # project memory seeded into /memories/
├── pyproject                       # package + pytest config
├── docs/assets/                    # module figures
├── evals/                          # ForgeBench-30 generator and ablation runner
├── skills/                         # progressive SKILL.md library
├── src/
│   ├── orchestrator.py             # build_deepforge_agent and memory seeding
│   ├── backends/storage_router.py  # Module 1
│   ├── subagents/                  # Module 2 (specs and verifier graph)
│   ├── middleware/governance.py    # Module 3
│   └── mcp/tool_adapter.py         # Module 4 (MCP half)
└── tests/                          # storage, subagents, governance, end-to-end
```

The remaining directories — `libs/`, `examples/`, `openwiki/`, `.github/` — are the upstream deepagents monorepo and
are included so the editable install and its tests run unmodified.

---

## Upstream

DeepForge is built on **[langchain-ai/deepagents](https://github.com/langchain-ai/deepagents)** (MIT), and this
repository vendors the upstream source tree so the added modules are reproducible. All four modules live under
`deepforge/`; upstream packages are unmodified. Thanks to the deepagents authors for the harness this work extends.

## License

MIT — see [LICENSE](./LICENSE). Vendored upstream files retain their original copyright (LangChain, Inc.).
