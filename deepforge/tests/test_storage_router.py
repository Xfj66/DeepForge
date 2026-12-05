from pathlib import Path

from deepagents.backends import FilesystemBackend, StateBackend, StoreBackend
from langgraph.store.memory import InMemoryStore

from src.backends.storage_router import StorageConfig, build_storage_stack


def test_composite_routes_and_workspace_persistence(tmp_path: Path):
    """Verify /workspace/ writes land on disk in the sandbox dir while /memories/ writes go to the Store without touching disk."""
    ws = tmp_path / "workspace"
    stack = build_storage_stack(
        StorageConfig(workspace_dir=str(ws), default_tenant_id="tenant-a")
    )

    assert isinstance(stack.backend.default, StateBackend)
    assert isinstance(stack.backend.routes["/workspace/"], FilesystemBackend)
    assert isinstance(stack.backend.routes["/memories/"], StoreBackend)

    # 1. /workspace/ writes must land under the ws directory
    write_ws = stack.backend.write("/workspace/hello.py", "print('hello deepforge')\n")
    assert write_ws.error is None
    assert (ws / "hello.py").exists()
    assert "hello deepforge" in (ws / "hello.py").read_text(encoding="utf-8")

    # 2. /memories/ writes must persist in the StoreBackend without polluting the local workspace dir
    write_mem = stack.backend.write("/memories/conventions.md", "always run pytest before commit")
    assert write_mem.error is None
    assert not (ws / "conventions.md").exists()
    mem_listing = stack.backend.ls("/memories/")
    assert mem_listing.error is None
    assert any("conventions.md" in e["path"] for e in (mem_listing.entries or []))


def test_tenant_memory_namespace_isolation(tmp_path: Path):
    """Verify /memories/ data is fully isolated per tenant when sharing one BaseStore."""
    shared_store = InMemoryStore()
    stack_a = build_storage_stack(
        StorageConfig(workspace_dir=str(tmp_path / "ws_a"), default_tenant_id="tenant-a"),
        store=shared_store,
    )
    stack_b = build_storage_stack(
        StorageConfig(workspace_dir=str(tmp_path / "ws_b"), default_tenant_id="tenant-b"),
        store=shared_store,
    )

    res_a = stack_a.backend.write("/memories/secret_note.md", "tenant A private workflow")
    assert res_a.error is None

    # tenant-b must not see tenant-a memory files
    list_b = stack_b.backend.ls("/memories/")
    assert list_b.error is None
    assert not any("secret_note.md" in e["path"] for e in (list_b.entries or []))


def test_storage_config_path_validation():
    """Verify the whitelist, the sensitive-path blocklist, and traversal blocking."""
    cfg = StorageConfig()

    ok, norm = cfg.validate_path("/workspace/src/app.py", for_write=True)
    assert ok is True and norm == "/workspace/src/app.py"

    # Block a write outside the whitelist
    ok, reason = cfg.validate_path("/etc/passwd", for_write=True)
    assert ok is False and "whitelist" in reason

    # Block sensitive credential files
    ok, reason = cfg.validate_path("/workspace/.env", for_write=True)
    assert ok is False and ".env" in reason

    # Block path traversal
    ok, reason = cfg.validate_path("/workspace/../../outside.txt", for_write=True)
    assert ok is False and "traversal" in reason