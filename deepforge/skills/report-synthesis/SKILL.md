---
name: report-synthesis
description: Turn multi-file research evidence and verification results into a structured engineering diagnosis or delivery report. Load on demand when writing to /workspace/.
---

# Structured Engineering Report Skill

## Output template
Every `.md` analysis report written to `/workspace/` must contain the following four fixed sections:
1. **Executive Summary**: 2-3 sentences stating the core conclusion and the key numeric metrics.
2. **Evidence Table**: a Markdown table listing the source file paths, key fields/line numbers, and concrete values behind each claim.
3. **Root Cause & Risks**: explain what caused the anomaly, its blast radius, and any security hazards that were avoided.
4. **Actionable Next Steps**: give concrete, executable fix or optimization recommendations.
