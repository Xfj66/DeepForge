import posixpath
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from deepagents.backends import (
    CompositeBackend,
    FilesystemBackend,
    StateBackend,
    StoreBackend,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore


@dataclass(frozen=True)
class StorageConfig:
    """Layered storage and path-safety boundary configuration shared by every module."""

    workspace_dir: str = "./workspace"
    default_tenant_id: str = "local-dev"
    max_file_size_mb: int = 10
    # Whitelist of virtual path prefixes that may be written
    writable_prefixes: tuple[str, ...] = ("/workspace/", "/memories/", "/drafts/")
    # Sensitive path fragments that may never be written or deleted
    protected_patterns: tuple[str, ...] = (
        ".env",
        "secrets",
        "credentials",
        ".git/",
        "prod_config",
        "id_rsa",
    )

    @staticmethod
    def normalize_virtual_path(raw_path: str) -> str:
        """Normalize to POSIX style so Windows backslashes and duplicate slashes cannot bypass validation."""
        cleaned = raw_path.strip().replace("\\", "/")
        if not cleaned.startswith("/"):
            cleaned = "/" + cleaned
        return posixpath.normpath(cleaned)

    def validate_path(self, raw_path: str, *, for_write: bool = False) -> tuple[bool, str]:
        """
        Validate a target path against the safety boundary:
        1. Reject directory traversal (`..` or `~`);
        2. Writes/deletes must match the writable_prefixes whitelist;
        3. Reject protected_patterns sensitive path fragments.
        """
        raw_posix = raw_path.strip().replace("\\", "/")
        if ".." in raw_posix.split("/") or raw_posix.startswith("~"):
            return False, f"Illegal path traversal sequence detected: {raw_path}"

        norm_path = self.normalize_virtual_path(raw_path)
        lower_path = norm_path.lower()

        for pattern in self.protected_patterns:
            if pattern.lower() in lower_path:
                return False, f"Path matched sensitive protection rule `{pattern}`; access denied: {norm_path}"

        if for_write and not any(norm_path.startswith(p) for p in self.writable_prefixes):
            allowed = ", ".join(self.writable_prefixes)
            return False, f"Write path is outside the whitelist (allowed prefixes: {allowed}): {norm_path}"

        return True, norm_path


@dataclass
class StorageStack:
    """Aggregates the composite backend, cross-session store, and checkpointer passed to create_deep_agent."""

    backend: CompositeBackend
    store: Any
    checkpointer: Any
    config: StorageConfig = field(default_factory=StorageConfig)


def _resolve_memory_namespace(runtime: Any, default_tenant: str) -> tuple[str, ...]:
    """
    Resolve the cross-session StoreBackend namespace:
    - Under LangGraph Server deployments, isolate by user identity;
    - For local runs and offline unit tests, fall back safely to default_tenant.
    """
    server_info = getattr(runtime, "server_info", None)
    user = getattr(server_info, "user", None) if server_info else None
    identity = getattr(user, "identity", None) if user else None
    tenant = str(identity).strip() if identity else default_tenant
    return (tenant, "deepforge_memories")


def build_storage_stack(
    config: StorageConfig | None = None,
    *,
    store: Any | None = None,
    checkpointer: Any | None = None,
) -> StorageStack:
    """
    Build the three-tier composite storage routing stack:
    1. default (unmatched prefixes such as /drafts/): StateBackend -- thread-scoped scratch and result offloading, not persisted to disk.
    2. /workspace/ : FilesystemBackend(virtual_mode=True) -- sandboxed local workspace.
    3. /memories/  : StoreBackend -- cross-session persistent memory backed by a LangGraph BaseStore.
    """
    cfg = config or StorageConfig()
    workspace_path = Path(cfg.workspace_dir).resolve()
    workspace_path.mkdir(parents=True, exist_ok=True)

    resolved_store = store if store is not None else InMemoryStore()
    resolved_checkpointer = checkpointer if checkpointer is not None else InMemorySaver()

    composite_backend = CompositeBackend(
        default=StateBackend(),
        routes={
            "/workspace/": FilesystemBackend(
                root_dir=str(workspace_path),
                virtual_mode=True,
                max_file_size_mb=cfg.max_file_size_mb,
            ),
            "/memories/": StoreBackend(
                store=resolved_store,
                namespace=lambda rt: _resolve_memory_namespace(rt, cfg.default_tenant_id),
            ),
        },
    )

    return StorageStack(
        backend=composite_backend,
        store=resolved_store,
        checkpointer=resolved_checkpointer,
        config=cfg,
    )
