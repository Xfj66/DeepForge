from pathlib import Path
from typing import Any, Sequence

from deepagents import create_deep_agent
from langchain_core.language_models import BaseChatModel

from src.backends.storage_router import StorageConfig, StorageStack, build_storage_stack
from src.subagents.specs import build_default_subagents


DEFAULT_SYSTEM_PROMPT = """You are the DeepForge orchestrator, responsible for decomposing and reliably delivering complex engineering tasks.

Path and storage conventions:
1. Write scratch drafts, intermediate reasoning, and oversized tool outputs to `/drafts/` (thread-scoped, so local disk is not polluted);
2. Write final deliverable code, scripts, and reports to `/workspace/`;
3. Write reusable cross-session experience, project conventions, and pitfall rules to `/memories/`.
4. Never read or write `.env`, credentials, or `.git/` and other sensitive paths.
"""


def build_deepforge_agent(
    model: str | BaseChatModel,
    *,
    storage: StorageStack | None = None,
    storage_config: StorageConfig | None = None,
    extra_tools: Sequence[Any] = (),
    subagents: list[Any] | None = None,
    extra_middleware: Sequence[Any] = (),
    skills: list[str] | None = None,
    memory: list[str] | None = None,
    interrupt_on: dict[str, Any] | None = None,
    enable_default_subagents: bool = True,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
):
    """Assemble the DeepForge multi-agent execution engine."""
    stack = storage or build_storage_stack(storage_config)

    if subagents is None and enable_default_subagents:
        subagents = build_default_subagents(workspace_dir=stack.config.workspace_dir)

    kwargs: dict[str, Any] = {
        "model": model,
        "tools": list(extra_tools),
        "system_prompt": system_prompt,
        "backend": stack.backend,
        "store": stack.store,
        "checkpointer": stack.checkpointer,
    }
    if subagents:
        kwargs["subagents"] = subagents
    if extra_middleware:
        kwargs["middleware"] = list(extra_middleware)
    if skills:
        kwargs["skills"] = skills
    if memory:
        kwargs["memory"] = memory
    if interrupt_on:
        kwargs["interrupt_on"] = interrupt_on

    return create_deep_agent(**kwargs)


def seed_project_assets_to_memory(stack: StorageStack) -> tuple[list[str], list[str]]:
    """Publish AGENTS.md and the progressive SKILL.md library into `/memories/` at startup."""
    project_root = Path(__file__).resolve().parents[1]
    mem_sources: list[str] = []
    skill_sources: list[str] = ["/memories/skills/"]

    agents_md = project_root / "AGENTS.md"
    if agents_md.exists():
        stack.backend.write("/memories/AGENTS.md", agents_md.read_text(encoding="utf-8"))
        mem_sources.append("/memories/AGENTS.md")

    skills_dir = project_root / "skills"
    if skills_dir.exists():
        for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
            skill_name = skill_md.parent.name.replace("_", "-")
            virtual_path = f"/memories/skills/{skill_name}/SKILL.md"
            stack.backend.write(virtual_path, skill_md.read_text(encoding="utf-8"))
            skill_sources.append(virtual_path)

    return mem_sources, skill_sources
