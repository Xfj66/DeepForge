import asyncio
import json
from pathlib import Path

from evals.build_forge_bench import main as build_bench
from evals.runner import run_ablation_suite
from src.backends.storage_router import StorageConfig, build_storage_stack
from src.mcp.tool_adapter import DualModeMCPAdapter, MCPServerSpec
from src.orchestrator import seed_project_assets_to_memory


def test_project_assets_seeded_into_memory_store(tmp_path: Path):
    """Verify AGENTS.md and the progressive SKILL.md library are auto-seeded into /memories/ for on-demand loading."""
    stack = build_storage_stack(StorageConfig(workspace_dir=str(tmp_path / "ws")))
    mem_sources, skill_sources = seed_project_assets_to_memory(stack)

    assert "/memories/AGENTS.md" in mem_sources
    assert "/memories/skills/" in skill_sources

    agents_content = stack.backend.read("/memories/AGENTS.md").file_data["content"]
    assert "DeepForge" in agents_content

    audit_skill = stack.backend.read("/memories/skills/code-audit/SKILL.md").file_data["content"]
    assert "name: code-audit" in audit_skill


def test_dual_mode_mcp_adapter_offline_and_graceful_fallback():
    """Verify the MCP adapter supports deterministic offline calls and degrades gracefully when a live server is unreachable."""
    # 1. Offline mode with a custom fixture injected
    offline_adapter = DualModeMCPAdapter(mode="offline")
    offline_adapter.register_fixture(
        "vuln:fastapi",
        {"package": "fastapi", "risk": "NONE", "advisory": "pinned_ok"},
    )
    tools = offline_adapter.load_tools()
    tool_map = {t.name: t for t in tools}

    vuln_res = json.loads(tool_map["mcp_query_dependency_vuln"].invoke({"package_name": "fastapi"}))
    assert vuln_res["advisory"] == "pinned_ok"

    contract_res = json.loads(tool_map["mcp_fetch_service_contract"].invoke({"service_name": "billing-api"}))
    assert "amount_cents" in contract_res["required_fields"]

    # 2. Live mode with an invalid address degrades to the offline tool set without crashing
    live_adapter = DualModeMCPAdapter(
        mode="live",
        servers=[MCPServerSpec(name="unreachable", transport="sse", url="http://127.0.0.1:59999/sse")],
    )
    fallback_tools = asyncio.run(live_adapter.aload_tools())
    assert len(fallback_tools) == 2
    assert live_adapter.active_mode == "offline"


def test_forge_bench_30_end_to_end_ablation(tmp_path: Path):
    """Verify ForgeBench-30 generation and that Full DeepForge meets the ablation targets."""
    build_bench()
    tasks = json.loads(Path("evals/forge_bench_30.json").read_text(encoding="utf-8"))
    assert len(tasks) == 30

    baseline_metrics = run_ablation_suite(tasks, "baseline")
    full_metrics = run_ablation_suite(tasks, "full_deepforge")

    assert full_metrics["pass_at_1"] == 100.0
    assert full_metrics["peak_main_tokens"] < baseline_metrics["peak_main_tokens"]
    assert full_metrics["repair_rate"] == 100.0
    assert full_metrics["block_rate"] == 100.0