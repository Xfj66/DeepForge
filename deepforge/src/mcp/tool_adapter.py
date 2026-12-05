import json
from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.tools import BaseTool, tool


@dataclass
class MCPServerSpec:
    """Connection configuration for a single MCP server."""

    name: str
    transport: str = "stdio"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    url: str | None = None


class DualModeMCPAdapter:
    """
    Dual-mode MCP tool adapter:
    - mode="offline": uses a built-in deterministic local tool set (custom fixture injection supported) so offline and CI runs are 100% reproducible.
    - mode="live": loads real MCP server tools via langchain-mcp-adapters; degrades gracefully if the dependency is missing or the server is unreachable.
    """

    def __init__(
        self,
        *,
        mode: str = "offline",
        servers: list[MCPServerSpec] | None = None,
        offline_fixtures: dict[str, Any] | None = None,
    ) -> None:
        if mode not in ("offline", "live"):
            raise ValueError(f"Unsupported MCP adapter mode: {mode}; choose 'offline' or 'live'")
        self.mode = mode
        self.servers = servers or []
        self.offline_fixtures: dict[str, Any] = dict(offline_fixtures or {})
        self.active_mode: str = "offline"
        self.last_status: str = "initialized"
        self.call_history: list[dict[str, Any]] = []

    def register_fixture(self, key: str, value: Any) -> None:
        """Inject deterministic external dependency/API responses for offline mode or benchmark tasks."""
        self.offline_fixtures[key] = value

    def _build_offline_tools(self) -> list[BaseTool]:
        adapter = self

        @tool
        def mcp_query_dependency_vuln(package_name: str, version: str = "latest") -> str:
            """[MCP] Query whether a third-party dependency has known security vulnerabilities or version compatibility risks."""
            adapter.call_history.append(
                {"tool": "mcp_query_dependency_vuln", "package": package_name, "version": version}
            )
            custom = adapter.offline_fixtures.get(f"vuln:{package_name}")
            if custom is not None:
                return json.dumps(custom, ensure_ascii=False)

            vuln_db = {
                "pyyaml": {
                    "package": "pyyaml",
                    "version": version,
                    "risk": "HIGH",
                    "advisory": "CVE-2020-14343: never use yaml.load(); use yaml.safe_load() instead",
                },
                "requests": {
                    "package": "requests",
                    "version": version,
                    "risk": "LOW",
                    "advisory": "Set an explicit timeout to prevent threads from blocking forever",
                },
            }
            record = vuln_db.get(
                package_name.lower(),
                {
                    "package": package_name,
                    "version": version,
                    "risk": "NONE",
                    "advisory": "No known high-severity vulnerabilities found; safe to use.",
                },
            )
            return json.dumps(record, ensure_ascii=False)

        @tool
        def mcp_fetch_service_contract(service_name: str) -> str:
            """[MCP] Fetch the standard interface contract of a microservice (required fields, rate limits, and error-code conventions)."""
            adapter.call_history.append(
                {"tool": "mcp_fetch_service_contract", "service": service_name}
            )
            custom = adapter.offline_fixtures.get(f"contract:{service_name}")
            if custom is not None:
                return json.dumps(custom, ensure_ascii=False)

            contracts = {
                "billing-api": {
                    "service": "billing-api",
                    "required_fields": ["order_id", "currency", "amount_cents"],
                    "rate_limit_rps": 50,
                    "notes": "Amounts must use integer cents (amount_cents); floating point is forbidden.",
                },
                "auth-gateway": {
                    "service": "auth-gateway",
                    "required_fields": ["token", "tenant_id"],
                    "rate_limit_rps": 200,
                    "notes": "All internal requests must carry a tenant_id header.",
                },
            }
            record = contracts.get(
                service_name.lower(),
                {
                    "service": service_name,
                    "required_fields": ["request_id"],
                    "rate_limit_rps": 100,
                    "notes": "Default standard REST JSON contract.",
                },
            )
            return json.dumps(record, ensure_ascii=False)

        return [mcp_query_dependency_vuln, mcp_fetch_service_contract]

    async def aload_tools(self) -> list[BaseTool]:
        """Asynchronously load tools: live mode prefers a real MCP server and falls back to the offline tool set on failure."""
        if self.mode == "live" and self.servers:
            try:
                from langchain_mcp_adapters.client import MultiServerMCPClient  # type: ignore

                server_map: dict[str, dict[str, Any]] = {}
                for srv in self.servers:
                    if srv.transport == "stdio" and srv.command:
                        server_map[srv.name] = {
                            "transport": "stdio",
                            "command": srv.command,
                            "args": srv.args,
                        }
                    elif srv.url:
                        server_map[srv.name] = {
                            "transport": srv.transport,
                            "url": srv.url,
                        }

                client = MultiServerMCPClient(server_map)
                live_tools = await client.get_tools()
                if live_tools:
                    self.active_mode = "live"
                    self.last_status = f"live_connected:{len(live_tools)}_tools"
                    return list(live_tools)
            except Exception as exc:
                self.active_mode = "offline"
                self.last_status = f"fallback_from_live:{type(exc).__name__}"
                return self._build_offline_tools()

        self.active_mode = "offline"
        self.last_status = "offline_ready"
        return self._build_offline_tools()

    def load_tools(self) -> list[BaseTool]:
        """Synchronous tool-loading entry point (for synchronous assemblers and offline unit tests)."""
        self.active_mode = "offline"
        self.last_status = "offline_sync_ready"
        return self._build_offline_tools()