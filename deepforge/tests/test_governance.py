from pathlib import Path
from typing import Any, List, Optional

from langchain.agents import create_agent
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from src.backends.storage_router import StorageConfig
from src.middleware.governance import (
    DelegationGovernanceMiddleware,
    GovernancePolicy,
    build_default_hitl_policy,
    build_hitl_resume_command,
)
from src.orchestrator import build_deepforge_agent


class GovernanceTestModel(BaseChatModel):
    """Deterministic test model covering path abuse, unbounded sub-agent delegation, and HITL approval of high-risk operations."""

    scenario: str = "path_guard"

    @property
    def _llm_type(self) -> str:
        return "governance-test-model"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "GovernanceTestModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]

        if self.scenario == "path_guard":
            # Step 1: try to write the sensitive .env file (should be blocked)
            if len(tool_msgs) == 0:
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/workspace/.env", "content": "SECRET=123"},
                            "id": "call_bad_env",
                        }
                    ],
                )
            # Step 2: try a traversal write (should be blocked)
            elif len(tool_msgs) == 1:
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/workspace/../../evil.py", "content": "x=1"},
                            "id": "call_bad_trav",
                        }
                    ],
                )
            # Step 3: switch to a compliant write to /workspace/app.py (should pass)
            elif len(tool_msgs) == 2:
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "write_file",
                            "args": {"file_path": "/workspace/app.py", "content": "OK = True"},
                            "id": "call_good_ws",
                        }
                    ],
                )
            else:
                msg = AIMessage(content="Corrected to a compliant path and finished the write.")
            return ChatResult(generations=[ChatGeneration(message=msg)])

        if self.scenario == "delegation_loop":
            # Simulate the orchestrator repeatedly delegating to the executor in a nested loop
            idx = len(tool_msgs) + 1
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {"subagent_type": "executor", "description": f"delegation {idx}"},
                        "id": f"call_task_{idx}",
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

        if self.scenario == "hitl_deploy":
            if len(tool_msgs) == 0:
                # First call of the high-risk deploy tool targets prod (triggers the HITL interrupt)
                msg = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "deploy_service",
                            "args": {"env": "prod", "version": "v1.2.0"},
                            "id": "call_deploy_1",
                        }
                    ],
                )
            else:
                msg = AIMessage(content=f"Deploy result confirmed: {tool_msgs[-1].content}")
            return ChatResult(generations=[ChatGeneration(message=msg)])

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="done"))])


def test_governance_blocks_unauthorized_paths_and_logs_audit():
    """Verify sensitive-path and traversal blocking, compliant-path passthrough, and audit-trail persistence."""

    @tool
    def write_file(file_path: str, content: str) -> str:
        """Write a workspace file."""
        return f"WRITTEN:{file_path}"

    agent = create_agent(
        model=GovernanceTestModel(scenario="path_guard"),
        tools=[write_file],
        checkpointer=InMemorySaver(),
        middleware=[
            DelegationGovernanceMiddleware(
                storage_config=StorageConfig(),
                policy=GovernancePolicy(max_blocked_ops=5),
            )
        ],
    )

    res = agent.invoke(
        {"messages": [HumanMessage(content="write the config and app files")]},
        config={"configurable": {"thread_id": "gov-path-1"}},
    )

    # Two unauthorized writes are blocked and the third compliant write succeeds
    assert len(res["blocked_ops"]) == 2
    assert res["blocked_ops"][0]["target"] == "/workspace/.env"
    assert res["blocked_ops"][1]["target"] == "/workspace/../../evil.py"
    assert res["total_tool_calls"] == 3
    assert any(
        isinstance(m, ToolMessage) and "WRITTEN:/workspace/app.py" in str(m.content)
        for m in res["messages"]
    )


def test_governance_enforces_delegation_budget_and_circuit_breaks():
    """Verify the delegation cap and the high-frequency violation circuit breaker (prevents orchestrator-subagent nesting)."""

    @tool
    def task(subagent_type: str, description: str) -> str:
        """Delegate a task to a sub-agent."""
        return f"DELEGATED_OK:{subagent_type}"

    agent = create_agent(
        model=GovernanceTestModel(scenario="delegation_loop"),
        tools=[task],
        checkpointer=InMemorySaver(),
        middleware=[
            DelegationGovernanceMiddleware(
                policy=GovernancePolicy(
                    max_delegations=2,
                    max_per_subagent=2,
                    max_blocked_ops=2,
                )
            )
        ],
    )

    res = agent.invoke(
        {"messages": [HumanMessage(content="delegate tasks repeatedly")]},
        config={"configurable": {"thread_id": "gov-deleg-1"}},
    )

    # The first two pass; the third and fourth are blocked over budget and trigger the safety circuit breaker
    assert res["delegation_count"] == 2
    assert res["per_subagent_calls"]["executor"] == 2
    assert len(res["blocked_ops"]) == 2
    assert "circuit breaker" in str(res["messages"][-1].content)


def test_hitl_interrupt_and_edit_resume_end_to_end(tmp_path: Path):
    """Verify a high-risk tool triggers the HITL interrupt and resumes intact after a human edits env='prod' to 'staging'."""
    executed_calls: list[dict[str, Any]] = []

    @tool
    def deploy_service(env: str, version: str) -> str:
        """Deploy a service version to the given environment."""
        executed_calls.append({"env": env, "version": version})
        return f"DEPLOYED({env}, {version})"

    hitl_policy = build_default_hitl_policy(extra_sensitive_tools=("deploy_service",))
    agent = build_deepforge_agent(
        model=GovernanceTestModel(scenario="hitl_deploy"),
        storage_config=StorageConfig(workspace_dir=str(tmp_path / "ws")),
        extra_tools=[deploy_service],
        enable_default_subagents=False,
        interrupt_on=hitl_policy,
    )

    config = {"configurable": {"thread_id": "hitl-thread-1"}}

    # 1. The first high-risk call must interrupt before execution; the real deploy function has not run yet
    interrupted_res = agent.invoke(
        {"messages": [HumanMessage(content="deploy version v1.2.0")]},
        config=config,
    )
    assert "__interrupt__" in interrupted_res
    assert len(executed_calls) == 0

    # 2. Human approval: use the edit decision to change env from prod to staging, then continue
    resume_cmd = build_hitl_resume_command(
        "edit",
        edited_tool_name="deploy_service",
        edited_args={"env": "staging", "version": "v1.2.0"},
    )
    final_res = agent.invoke(resume_cmd, config=config)

    assert "__interrupt__" not in final_res
    assert executed_calls == [{"env": "staging", "version": "v1.2.0"}]
    assert "DEPLOYED(staging, v1.2.0)" in str(final_res["messages"][-1].content)