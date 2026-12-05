import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Any, Literal
from typing_extensions import TypedDict

from langchain_core.messages import AIMessage, AnyMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

IGNORED_DIRS = {"__pycache__", ".venv", ".git", ".pytest_cache", "node_modules"}
DANGEROUS_CALLS = {"eval", "exec"}
SECRET_PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9]{16,}"), "Possible hardcoded API key (sk-...)"),
    (
        re.compile(r"""(?i)(api_key|secret_key|password)\s*=\s*['"][^'"]{6,}['"]"""),
        "Possible hardcoded sensitive credential",
    ),
]


class VerifierState(TypedDict):
    """Verifier graph state: messages is kept for compatibility with the deepagents CompiledSubAgent protocol."""

    messages: Annotated[list[AnyMessage], add_messages]
    target_files: list[str]
    static_issues: list[dict[str, Any]]
    has_blocking_static_error: bool
    verify_issues: list[dict[str, Any]]
    pytest_summary: str
    passed: bool


def _extract_target_files(workspace_root: Path, prompt_text: str) -> list[Path]:
    """Extract `/workspace/...` target files from the orchestrator prompt; scan the whole workspace if none are named."""
    mentioned = re.findall(r"/workspace/([\w./\-]+)", prompt_text)
    if mentioned:
        resolved: list[Path] = []
        for rel in dict.fromkeys(mentioned):
            candidate = (workspace_root / rel).resolve()
            # Keep the candidate inside the sandbox root
            if workspace_root.resolve() in candidate.parents or candidate == workspace_root.resolve():
                resolved.append(candidate)
        return resolved

    files: list[Path] = []
    if workspace_root.exists():
        for path in sorted(workspace_root.rglob("*")):
            if path.is_file() and not any(part in IGNORED_DIRS for part in path.parts):
                if path.suffix in {".py", ".json", ".md", ".txt"}:
                    files.append(path)
    return files


def _scan_python_ast(file_path: Path, rel_name: str, source: str) -> tuple[list[dict[str, Any]], bool]:
    """Deterministic AST-based static scan: syntax errors, dangerous calls, and bare except checks."""
    issues: list[dict[str, Any]] = []
    blocking = False

    try:
        tree = ast.parse(source, filename=rel_name)
    except SyntaxError as exc:
        issues.append(
            {
                "severity": "BLOCKER",
                "file": rel_name,
                "line": exc.lineno or 1,
                "rule": "python_syntax",
                "message": f"Python syntax error: {exc.msg}",
                "fix": "Fix the syntax around this line and re-run verification.",
            }
        )
        return issues, True

    for node in ast.walk(tree):
        # 1. Detect eval() / exec() / os.system()
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                func_name = f"{node.func.value.id}.{node.func.attr}"

            if func_name in DANGEROUS_CALLS or func_name == "os.system":
                blocking = True
                issues.append(
                    {
                        "severity": "BLOCKER",
                        "file": rel_name,
                        "line": getattr(node, "lineno", 1),
                        "rule": "dangerous_call",
                        "message": f"High-risk call `{func_name}` is forbidden",
                        "fix": "Use a safe parser (e.g. ast.literal_eval) or a controlled subprocess argument list instead.",
                    }
                )

        # 2. Detect bare except:
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(
                {
                    "severity": "WARNING",
                    "file": rel_name,
                    "line": getattr(node, "lineno", 1),
                    "rule": "bare_except",
                    "message": "Bare `except:` without an exception type",
                    "fix": "Catch a specific exception (e.g. `except ValueError:` or `except Exception:`).",
                }
            )

    return issues, blocking


def build_verifier_graph(
    workspace_dir: str | Path,
    *,
    run_pytest: bool = True,
    pytest_timeout_sec: int = 20,
    fail_fast_on_static_error: bool = True,
):
    """
    Build and compile the native LangGraph deterministic verification sub-graph.
    It can be mounted directly as the `runnable` of a deepagents `CompiledSubAgent`.
    """
    workspace_root = Path(workspace_dir).resolve()

    def static_scan_node(state: VerifierState) -> dict[str, Any]:
        last_text = str(state["messages"][-1].content) if state.get("messages") else ""
        target_paths = _extract_target_files(workspace_root, last_text)

        static_issues: list[dict[str, Any]] = []
        has_blocking = False
        tracked_rel_paths: list[str] = []

        if not target_paths:
            static_issues.append(
                {
                    "severity": "BLOCKER",
                    "file": "/workspace/",
                    "line": 0,
                    "rule": "missing_deliverable",
                    "message": "No verifiable deliverable file was found in the workspace.",
                    "fix": "Have the executor write code or a report to `/workspace/` before submitting for verification.",
                }
            )
            return {
                "target_files": [],
                "static_issues": static_issues,
                "has_blocking_static_error": True,
            }

        for path in target_paths:
            rel_name = (
                "/workspace/" + path.relative_to(workspace_root).as_posix()
                if workspace_root in path.parents
                else path.name
            )
            tracked_rel_paths.append(rel_name)

            if not path.exists():
                has_blocking = True
                static_issues.append(
                    {
                        "severity": "BLOCKER",
                        "file": rel_name,
                        "line": 0,
                        "rule": "file_not_found",
                        "message": f"Specified verification file does not exist: {rel_name}",
                        "fix": "Check the path spelling and make sure the file was written successfully.",
                    }
                )
                continue

            content = path.read_text(encoding="utf-8", errors="replace")
            if not content.strip():
                has_blocking = True
                static_issues.append(
                    {
                        "severity": "BLOCKER",
                        "file": rel_name,
                        "line": 1,
                        "rule": "empty_file",
                        "message": f"Empty file: {rel_name}",
                        "fix": "Provide the full implementation; empty files are not allowed.",
                    }
                )
                continue

            # Secret scan across all file types
            for lineno, line_text in enumerate(content.splitlines(), start=1):
                for pattern, desc in SECRET_PATTERNS:
                    if pattern.search(line_text):
                        has_blocking = True
                        static_issues.append(
                            {
                                "severity": "BLOCKER",
                                "file": rel_name,
                                "line": lineno,
                                "rule": "hardcoded_secret",
                                "message": desc,
                                "fix": "Remove the hardcoded secret and read it from an environment variable (os.getenv).",
                            }
                        )

            # Deterministic parsing by file suffix
            if path.suffix == ".py":
                py_issues, py_blocking = _scan_python_ast(path, rel_name, content)
                static_issues.extend(py_issues)
                has_blocking = has_blocking or py_blocking
            elif path.suffix == ".json":
                try:
                    json.loads(content)
                except json.JSONDecodeError as exc:
                    has_blocking = True
                    static_issues.append(
                        {
                            "severity": "BLOCKER",
                            "file": rel_name,
                            "line": exc.lineno,
                            "rule": "json_syntax",
                            "message": f"JSON parse failed: {exc.msg}",
                            "fix": "Fix the JSON formatting error (quotes, commas, or bracket matching).",
                        }
                    )

        return {
            "target_files": tracked_rel_paths,
            "static_issues": static_issues,
            "has_blocking_static_error": has_blocking,
        }

    def route_after_static_scan(
        state: VerifierState,
    ) -> Literal["deterministic_verify", "attribute_and_report"]:
        if fail_fast_on_static_error and state.get("has_blocking_static_error"):
            return "attribute_and_report"
        return "deterministic_verify"

    def deterministic_verify_node(state: VerifierState) -> dict[str, Any]:
        verify_issues: list[dict[str, Any]] = []
        pytest_summary = "pytest is disabled or the workspace has no test files."

        if not run_pytest:
            return {"verify_issues": verify_issues, "pytest_summary": pytest_summary}

        test_files = [
            p
            for p in workspace_root.rglob("test_*.py")
            if not any(part in IGNORED_DIRS for part in p.parts)
        ]
        if not test_files:
            return {"verify_issues": verify_issues, "pytest_summary": pytest_summary}

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short"],
                cwd=str(workspace_root),
                capture_output=True,
                text=True,
                timeout=pytest_timeout_sec,
            )
            combined_out = (proc.stdout + "\n" + proc.stderr).strip()
            pytest_summary = combined_out[-1200:] if combined_out else f"exit_code={proc.returncode}"

            if proc.returncode != 0:
                verify_issues.append(
                    {
                        "severity": "BLOCKER",
                        "file": "/workspace/tests",
                        "line": 0,
                        "rule": "pytest_failed",
                        "message": f"Unit tests failed (exit_code={proc.returncode})",
                        "fix": f"Use the pytest log below to locate and fix the logic defect:\n{pytest_summary}",
                    }
                )
        except subprocess.TimeoutExpired:
            pytest_summary = f"pytest timed out (>{pytest_timeout_sec}s)"
            verify_issues.append(
                {
                    "severity": "BLOCKER",
                    "file": "/workspace/tests",
                    "line": 0,
                    "rule": "pytest_timeout",
                    "message": pytest_summary,
                    "fix": "Look for infinite loops or blocking calls in the tests or the code under test.",
                }
            )

        return {"verify_issues": verify_issues, "pytest_summary": pytest_summary}

    def attribute_and_report_node(state: VerifierState) -> dict[str, Any]:
        static_issues = state.get("static_issues", [])
        verify_issues = state.get("verify_issues", [])
        all_issues = static_issues + verify_issues
        blocking_issues = [i for i in all_issues if i["severity"] == "BLOCKER"]
        passed = len(blocking_issues) == 0

        status_tag = "[VERIFIER_PASS]" if passed else "[VERIFIER_FAIL]"
        lines = [
            f"{status_tag} Deterministic verification finished",
            f"- Files scanned: {len(state.get('target_files', []))}",
            f"- BLOCKER: {len(blocking_issues)} | WARNING: {len(all_issues) - len(blocking_issues)}",
        ]
        if state.get("pytest_summary"):
            lines.append(f"- Test summary: {state['pytest_summary'].splitlines()[-1]}")

        if all_issues:
            lines.append("\n### Issue attribution and fix suggestions")
            for idx, item in enumerate(all_issues, start=1):
                loc = f"{item['file']}:{item['line']}" if item["line"] else item["file"]
                lines.append(
                    f"{idx}. [{item['severity']}][{item['rule']}] `{loc}` — {item['message']}\n"
                    f"   -> Suggested fix: {item['fix']}"
                )
        else:
            lines.append("\nAll static scans and deterministic tests passed; the result is ready to deliver.")

        report_text = "\n".join(lines)
        return {
            "passed": passed,
            "messages": [AIMessage(content=report_text)],
        }

    builder = StateGraph(VerifierState)
    builder.add_node("static_scan", static_scan_node)
    builder.add_node("deterministic_verify", deterministic_verify_node)
    builder.add_node("attribute_and_report", attribute_and_report_node)

    builder.add_edge(START, "static_scan")
    builder.add_conditional_edges(
        "static_scan",
        route_after_static_scan,
        {
            "deterministic_verify": "deterministic_verify",
            "attribute_and_report": "attribute_and_report",
        },
    )
    builder.add_edge("deterministic_verify", "attribute_and_report")
    builder.add_edge("attribute_and_report", END)

    return builder.compile()