from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from src.subagents.specs import build_default_subagents
from src.subagents.verifier_graph import build_verifier_graph


def test_verifier_catches_syntax_and_security_and_fails_fast(tmp_path: Path):
    """Verify that syntax errors and dangerous calls / hardcoded secrets block at static scan and skip pytest."""
    (tmp_path / "broken.py").write_text("def bad_func(:\n    pass\n", encoding="utf-8")
    (tmp_path / "unsafe.py").write_text(
        'API_KEY = "sk-1234567890abcdef1234"\n'
        "def run(expr):\n"
        "    return eval(expr)\n",
        encoding="utf-8",
    )

    graph = build_verifier_graph(tmp_path, run_pytest=True, fail_fast_on_static_error=True)
    result = graph.invoke(
        {"messages": [HumanMessage(content="verify /workspace/broken.py and /workspace/unsafe.py")]}
    )

    assert result["passed"] is False
    assert result["has_blocking_static_error"] is True
    # Fail-fast is in effect; the deterministic_verify node was never reached
    assert result.get("pytest_summary") is None

    rules = {item["rule"] for item in result["static_issues"]}
    assert {"python_syntax", "dangerous_call", "hardcoded_secret"}.issubset(rules)

    final_msg = result["messages"][-1]
    assert isinstance(final_msg, AIMessage)
    assert "[VERIFIER_FAIL]" in str(final_msg.content)


def test_verifier_runs_pytest_and_attributes_failure(tmp_path: Path):
    """Verify that pytest runs after a clean static scan and its failure log becomes structured fix suggestions."""
    (tmp_path / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a - b\n",
        encoding="utf-8",
    )
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    graph = build_verifier_graph(tmp_path, run_pytest=True)
    result = graph.invoke({"messages": [HumanMessage(content="verify all files in the workspace")]})

    assert result["passed"] is False
    assert result["has_blocking_static_error"] is False
    assert any(i["rule"] == "pytest_failed" for i in result["verify_issues"])
    assert "[VERIFIER_FAIL]" in str(result["messages"][-1].content)
    assert "assert -1 == 5" in result["pytest_summary"]


def test_verifier_passes_clean_workspace(tmp_path: Path):
    """Verify that compliant code with green tests yields [VERIFIER_PASS]."""
    (tmp_path / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    graph = build_verifier_graph(tmp_path, run_pytest=True)
    result = graph.invoke({"messages": [HumanMessage(content="verify the final code")]})

    assert result["passed"] is True
    assert result["static_issues"] == []
    assert result["verify_issues"] == []
    assert "[VERIFIER_PASS]" in str(result["messages"][-1].content)


def test_default_subagents_factory_structure(tmp_path: Path):
    """Verify the heterogeneous trio conforms to the deepagents SubAgent / CompiledSubAgent protocol."""
    subagents = build_default_subagents(workspace_dir=tmp_path, run_pytest=False)
    names = [s["name"] for s in subagents]
    assert names == ["researcher", "executor", "verifier"]

    # researcher / executor are declarative SubAgents (with system_prompt)
    assert "system_prompt" in subagents[0]
    assert "system_prompt" in subagents[1]
    # verifier is a native LangGraph CompiledSubAgent (with an executable runnable)
    assert "runnable" in subagents[2]
    assert callable(getattr(subagents[2]["runnable"], "invoke", None))