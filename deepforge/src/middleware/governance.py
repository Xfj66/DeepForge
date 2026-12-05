from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal
from typing_extensions import NotRequired

from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain.agents.middleware.types import ToolCallRequest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.runtime import Runtime
from langgraph.types import Command

from src.backends.storage_router import StorageConfig

WRITE_TOOL_NAMES = {
    "write_file",
    "edit_file",
    "delete_file",
    "multi_edit",
    "save_file",
}
READ_TOOL_NAMES = {
    "read_file",
    "ls",
    "glob",
    "grep",
}
DELEGATION_TOOL_NAMES = {
    "task",
    "delegate_task",
}
PATH_ARG_KEYS = ("file_path", "path", "target_path", "destination", "filename")


class GovernanceState(AgentState):
    """Extended graph state: delegation counters, blocked-operation records, and audit trail persisted via the checkpointer."""

    delegation_count: NotRequired[int]
    per_subagent_calls: NotRequired[dict[str, int]]
    total_tool_calls: NotRequired[int]
    blocked_ops: NotRequired[list[dict[str, Any]]]
    audit_log: NotRequired[list[dict[str, Any]]]


@dataclass(frozen=True)
class GovernancePolicy:
    """Runtime safety and budget governance thresholds for DeepForge."""

    max_delegations: int = 8
    max_per_subagent: int = 4
    max_total_tool_calls: int = 30
    max_blocked_ops: int = 3
    enforce_read_boundary: bool = True
    max_audit_entries: int = 50


class DelegationGovernanceMiddleware(AgentMiddleware[GovernanceState]):
    """
    Safety governance and delegation budget middleware:
    1. Path safety boundary: block unauthorized writes, sensitive file access, and path traversal against StorageConfig.
    2. Delegation budget control: cap total sub-agent delegations and per-sub-agent invocation rounds to prevent multi-agent loops.
    3. Global budget circuit breaker: terminate early via jump_to="end" once the step cap or blocked-operation cap is hit.
    """

    state_schema = GovernanceState

    def __init__(
        self,
        storage_config: StorageConfig | None = None,
        policy: GovernancePolicy | None = None,
    ) -> None:
        super().__init__()
        self.storage_config = storage_config or StorageConfig()
        self.policy = policy or GovernancePolicy()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _extract_path_arg(args: dict[str, Any]) -> str | None:
        for key in PATH_ARG_KEYS:
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

    @staticmethod
    def _extract_subagent_name(args: dict[str, Any]) -> str:
        for key in ("subagent_type", "agent_name", "name", "recipient"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return "unknown_subagent"

    @staticmethod
    def _merge_command_with_state(
        downstream: Command,
        gov_updates: dict[str, Any],
    ) -> Command:
        """Atomically merge state updates when a downstream tool (e.g. the deepagents task tool) itself returns a Command."""
        base_update = dict(downstream.update) if isinstance(downstream.update, dict) else {}
        base_update.update(gov_updates)
        return Command(
            graph=downstream.graph,
            update=base_update,
            resume=downstream.resume,
            goto=downstream.goto,
        )

    def _deny_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        reason: str,
        target: str,
        blocked_ops: list[dict[str, Any]],
        audit_log: list[dict[str, Any]],
        total_calls: int,
        delegation_count: int,
        per_subagent: dict[str, int],
    ) -> Command:
        event = {
            "ts": self._now_iso(),
            "tool": tool_name,
            "target": target,
            "decision": "BLOCKED",
            "reason": reason,
        }
        new_blocked = [*blocked_ops, event]
        new_audit = [*audit_log, event][-self.policy.max_audit_entries :]

        blocked_msg = ToolMessage(
            tool_call_id=tool_call_id,
            name=tool_name,
            status="error",
            content=(
                f"[Governance] Tool `{tool_name}` call was rejected by the policy engine.\n"
                f"- Reason: {reason}\n"
                f"- Compliance guidance: write deliverables to `/workspace/`, drafts to `/drafts/`, "
                f"and experience to `/memories/`; never access `.env`, credentials, or exceed the delegation budget."
            ),
        )
        return Command(
            update={
                "messages": [blocked_msg],
                "blocked_ops": new_blocked,
                "audit_log": new_audit,
                "total_tool_calls": total_calls + 1,
                "delegation_count": delegation_count,
                "per_subagent_calls": per_subagent,
            }
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        state = request.state
        tool_call = request.tool_call
        tool_name = tool_call["name"]
        tool_args = tool_call.get("args") or {}
        tool_call_id = tool_call["id"]

        delegation_count: int = state.get("delegation_count", 0)
        per_subagent: dict[str, int] = dict(state.get("per_subagent_calls", {}))
        total_calls: int = state.get("total_tool_calls", 0)
        blocked_ops: list[dict[str, Any]] = list(state.get("blocked_ops", []))
        audit_log: list[dict[str, Any]] = list(state.get("audit_log", []))

        # 1. Path safety boundary (writes enforce whitelist + blocklist; reads enforce the sensitive blocklist and traversal checks)
        is_write_tool = tool_name in WRITE_TOOL_NAMES
        is_read_tool = tool_name in READ_TOOL_NAMES
        path_arg = self._extract_path_arg(tool_args) if isinstance(tool_args, dict) else None

        if path_arg is not None and (is_write_tool or (is_read_tool and self.policy.enforce_read_boundary)):
            allowed, detail = self.storage_config.validate_path(path_arg, for_write=is_write_tool)
            if not allowed:
                return self._deny_tool_call(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    reason=detail,
                    target=path_arg,
                    blocked_ops=blocked_ops,
                    audit_log=audit_log,
                    total_calls=total_calls,
                    delegation_count=delegation_count,
                    per_subagent=per_subagent,
                )

        # 2. Multi-agent delegation budget (prevents unbounded orchestrator-to-subagent nesting)
        is_delegation = tool_name in DELEGATION_TOOL_NAMES
        target_label = path_arg or "-"

        if is_delegation:
            subagent_name = self._extract_subagent_name(tool_args if isinstance(tool_args, dict) else {})
            target_label = f"subagent:{subagent_name}"
            sub_calls = per_subagent.get(subagent_name, 0)

            if delegation_count >= self.policy.max_delegations:
                return self._deny_tool_call(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    reason=(
                        f"Per-task sub-agent delegation cap reached ({self.policy.max_delegations}), "
                        "further delegation is forbidden; summarize and deliver from existing results."
                    ),
                    target=target_label,
                    blocked_ops=blocked_ops,
                    audit_log=audit_log,
                    total_calls=total_calls,
                    delegation_count=delegation_count,
                    per_subagent=per_subagent,
                )

            if sub_calls >= self.policy.max_per_subagent:
                return self._deny_tool_call(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    reason=(
                        f"Sub-agent `{subagent_name}` has already been called {sub_calls} times "
                        f"(cap {self.policy.max_per_subagent}); repeated delegation is forbidden."
                    ),
                    target=target_label,
                    blocked_ops=blocked_ops,
                    audit_log=audit_log,
                    total_calls=total_calls,
                    delegation_count=delegation_count,
                    per_subagent=per_subagent,
                )

            delegation_count += 1
            per_subagent[subagent_name] = sub_calls + 1

        # 3. Allow execution and record the audit entry
        result = handler(request)
        audit_entry = {
            "ts": self._now_iso(),
            "tool": tool_name,
            "target": target_label,
            "decision": "ALLOWED",
            "reason": "ok",
        }
        new_audit = [*audit_log, audit_entry][-self.policy.max_audit_entries :]
        gov_updates: dict[str, Any] = {
            "delegation_count": delegation_count,
            "per_subagent_calls": per_subagent,
            "total_tool_calls": total_calls + 1,
            "audit_log": new_audit,
        }

        if isinstance(result, ToolMessage):
            return Command(update={"messages": [result], **gov_updates})
        if isinstance(result, Command):
            return self._merge_command_with_state(result, gov_updates)
        return result

    @hook_config(can_jump_to=["end"])
    def before_model(
        self, state: GovernanceState, runtime: Runtime
    ) -> dict[str, Any] | None:
        """Global budget and high-frequency violation circuit breaker to avoid runaway token consumption."""
        total_calls = state.get("total_tool_calls", 0)
        blocked_count = len(state.get("blocked_ops", []))

        if blocked_count >= self.policy.max_blocked_ops:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"Safety governance circuit breaker triggered: {blocked_count} unauthorized "
                            "or over-budget operations detected. Execution was terminated automatically "
                            "and the audit record was retained."
                        )
                    )
                ],
                "jump_to": "end",
            }

        if total_calls >= self.policy.max_total_tool_calls:
            return {
                "messages": [
                    AIMessage(
                        content=(
                            f"The global tool-call budget ({self.policy.max_total_tool_calls} steps) has been "
                            "reached. Execution stopped automatically and the workspace artifacts produced so far were summarized."
                        )
                    )
                ],
                "jump_to": "end",
            }

        return None


def build_default_hitl_policy(
    *,
    require_approval_for_delete: bool = True,
    require_approval_for_shell: bool = True,
    extra_sensitive_tools: tuple[str, ...] = (),
) -> dict[str, Any]:
    """
    Build the human-in-the-loop interrupt policy passed to create_deep_agent(..., interrupt_on=...):
    - Supports approve (run as-is), edit (modify arguments then run), and reject (deny and feed back to the model).
    """
    decisions_spec = {"allowed_decisions": ["approve", "edit", "reject"]}
    policy: dict[str, Any] = {}

    if require_approval_for_delete:
        policy["delete_file"] = decisions_spec
    if require_approval_for_shell:
        policy["execute"] = decisions_spec
    for tool_name in extra_sensitive_tools:
        policy[tool_name] = decisions_spec

    return policy


def build_hitl_resume_command(
    decision_type: Literal["approve", "edit", "reject"],
    *,
    edited_tool_name: str | None = None,
    edited_args: dict[str, Any] | None = None,
    reject_message: str | None = None,
) -> Command:
    """Build a LangGraph Command(resume=...) that resumes a paused HITL run."""
    if decision_type == "approve":
        decision: dict[str, Any] = {"type": "approve"}
    elif decision_type == "edit":
        if not edited_tool_name or edited_args is None:
            raise ValueError("decision_type='edit' requires both edited_tool_name and edited_args")
        decision = {
            "type": "edit",
            "edited_action": {
                "name": edited_tool_name,
                "args": edited_args,
            },
        }
    else:
        decision = {
            "type": "reject",
            "message": reject_message or "The human reviewer rejected this high-risk operation; use a safe alternative.",
        }

    return Command(resume={"decisions": [decision]})
