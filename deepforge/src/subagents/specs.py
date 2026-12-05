from pathlib import Path
from typing import Any, Sequence

from langchain_core.language_models import BaseChatModel

from src.subagents.verifier_graph import build_verifier_graph

RESEARCHER_SYSTEM_PROMPT = """You are the DeepForge read-only research sub-agent (Researcher). Your job is to perform codebase search, multi-file reading, and evidence distillation inside an isolated context.

Guidelines:
1. Perform read-only retrieval and analysis only; never modify any deliverable code under `/workspace/`;
2. Never return large raw file contents to the orchestrator. Distill them into structured conclusions with precise file paths, function names, or line numbers as evidence;
3. When you find historical constraints or key interface definitions, explicitly list potential risk points so the Executor can avoid them.
"""

EXECUTOR_SYSTEM_PROMPT = """You are the DeepForge implementation sub-agent (Executor). Your job is to write code, refactor, and write documents based on the orchestrator's plan and research evidence.

Guidelines:
1. Write all final deliverables to `/workspace/` and intermediate drafts to `/drafts/`;
2. Never hardcode secrets, use `eval`/`exec`, or modify protected paths such as `.env` or `.git/`;
3. When you receive a `[VERIFIER_FAIL]` attribution list from the Verifier, fix each item individually and explain every change in your return summary.
"""


def build_researcher_subagent(
    *,
    model: str | BaseChatModel | None = None,
    extra_tools: Sequence[Any] = (),
    skills: list[str] | None = None,
) -> dict[str, Any]:
    """Build the read-only declarative research SubAgent (isolates long-text reading context)."""
    spec: dict[str, Any] = {
        "name": "researcher",
        "description": (
            "Read-only sub-agent for multi-file code search, long-document analysis, and requirements research. "
            "Delegate to it first when a task requires reading lots of source code or logs without bloating the orchestrator context."
        ),
        "system_prompt": RESEARCHER_SYSTEM_PROMPT,
    }
    if model is not None:
        spec["model"] = model
    if extra_tools:
        spec["tools"] = list(extra_tools)
    if skills:
        spec["skills"] = skills
    return spec


def build_executor_subagent(
    *,
    model: str | BaseChatModel | None = None,
    extra_tools: Sequence[Any] = (),
    skills: list[str] | None = None,
) -> dict[str, Any]:
    """Build the implementation declarative SubAgent (focused on file edits and delivering solutions)."""
    spec: dict[str, Any] = {
        "name": "executor",
        "description": (
            "Execution sub-agent for writing code, editing multiple files, and generating reports. "
            "Use it when requirements are clear or after the Verifier returns a rework list."
        ),
        "system_prompt": EXECUTOR_SYSTEM_PROMPT,
    }
    if model is not None:
        spec["model"] = model
    if extra_tools:
        spec["tools"] = list(extra_tools)
    if skills:
        spec["skills"] = skills
    return spec


def build_verifier_subagent(
    workspace_dir: str | Path,
    *,
    run_pytest: bool = True,
    pytest_timeout_sec: int = 20,
) -> dict[str, Any]:
    """Build the native LangGraph CompiledSubAgent deterministic verification graph."""
    compiled_graph = build_verifier_graph(
        workspace_dir=workspace_dir,
        run_pytest=run_pytest,
        pytest_timeout_sec=pytest_timeout_sec,
    )
    return {
        "name": "verifier",
        "description": (
            "Deterministic code and deliverable verification sub-graph (no subjective guessing). "
            "Runs AST syntax checks, safety scans, and pytest, returning either [VERIFIER_PASS] or a line-numbered fix list. "
            "Must be invoked after the Executor finishes writing and before the final user reply."
        ),
        "runnable": compiled_graph,
    }


def build_default_subagents(
    workspace_dir: str | Path,
    *,
    researcher_model: str | BaseChatModel | None = None,
    executor_model: str | BaseChatModel | None = None,
    executor_tools: Sequence[Any] = (),
    executor_skills: list[str] | None = None,
    run_pytest: bool = True,
) -> list[dict[str, Any]]:
    """Assemble the DeepForge heterogeneous trio in one call: Researcher + Executor + Verifier(CompiledSubAgent)."""
    return [
        build_researcher_subagent(model=researcher_model),
        build_executor_subagent(
            model=executor_model,
            extra_tools=executor_tools,
            skills=executor_skills,
        ),
        build_verifier_subagent(workspace_dir=workspace_dir, run_pytest=run_pytest),
    ]
