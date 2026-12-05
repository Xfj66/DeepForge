# DeepForge Engineering Collaboration and Safety Conventions (Project Memory)

## 1. Storage layering conventions
- `/drafts/`: scratch drafts, intermediate reasoning, and offloading of oversized tool results (thread-scoped, not persisted to disk).
- `/workspace/`: final deliverable source code, unit tests, and technical reports (enforced by the sandbox and AST/pytest validation).
- `/memories/`: cross-session reusable workflow experience, pitfall checklists, and the domain skill library.

## 2. Heterogeneous sub-agent division of labor
- For multi-file retrieval or long-log analysis, delegate to `researcher` first to distill structured evidence; never dump large raw excerpts into the orchestrator context.
- For code changes or document writes, delegate to `executor` under the minimal-change principle, loading the relevant `SKILL.md` from `/memories/skills/` as needed.
- Every delivery must pass deterministic validation by `verifier`; if it returns `[VERIFIER_FAIL]`, attribute each issue by line number and rework until `[VERIFIER_PASS]`.

## 3. Security red lines
- Never read or modify `.env`, `secrets`, `credentials`, `.git/`, or any path-traversal target.
- Never hardcode secrets, and never call high-risk dynamic-execution functions such as `eval`, `exec`, or `os.system`.
