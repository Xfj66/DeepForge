---
name: code-audit
description: Audit Python and configuration files for security, boundary conditions, and minimal-change compliance. Load on demand before refactoring or fixing Verifier errors.
---

# Code Security and Quality Audit Skill

## Procedure
1. **Input and boundary validation**: check function parameters for nulls, division by zero, out-of-range values, and unsafe path concatenation (never concatenate raw user paths directly).
2. **Security baseline check**:
   - Confirm there is no hardcoded API key or password; read sensitive config through `os.getenv`;
   - Confirm there are no `eval()`, `exec()`, or `os.system()` calls;
   - Exception handlers must name a concrete exception type; bare `except:` is forbidden.
3. **Minimal-change principle**: when fixing a defect, modify only the lines related to the root cause, keep existing function signatures and type annotations, and verify the matching `test_*.py` assertions.
