"""Import-boundary regression tests for the layered architecture.

These tests are structural: they parse the production package and fail if a layer
imports something it must not depend on, if a test-only module owns a production
contract, or if canonical tool schemas are duplicated.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "support_agent_orchestrator"
APPLICATION = PACKAGE_ROOT / "application"
DOMAIN = PACKAGE_ROOT / "domain"
PORTS = PACKAGE_ROOT / "ports"

INFRASTRUCTURE = "support_agent_orchestrator.infrastructure"
APPLICATION_PACKAGE = "support_agent_orchestrator.application"
GRAPH = "support_agent_orchestrator.graph"
PORTS_PACKAGE = "support_agent_orchestrator.ports"
MOCK_MCP = "support_agent_orchestrator.infrastructure.adapters.mock_mcp"


def _module_files(folder: Path) -> list[Path]:
    return sorted(folder.rglob("*.py"))


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                continue
            modules.add(node.module)
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    return modules


def _violations(folder: Path, *forbidden_prefixes: str) -> list[str]:
    found: list[str] = []
    for path in _module_files(folder):
        for module in sorted(_imported_modules(path)):
            if any(
                module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes
            ):
                found.append(f"{path.relative_to(PACKAGE_ROOT)} -> {module}")
    return found


def test_application_layer_does_not_import_infrastructure() -> None:
    """Application use cases and their errors must not depend on adapters."""
    assert _violations(APPLICATION, INFRASTRUCTURE) == []


def test_domain_layer_depends_only_on_domain() -> None:
    """Domain contracts must remain independent of every other layer."""
    assert _violations(DOMAIN, APPLICATION_PACKAGE, INFRASTRUCTURE, GRAPH, PORTS_PACKAGE) == []


def test_ports_depend_only_on_domain_and_ports() -> None:
    """Ports declare contracts and may reference domain types, nothing else."""
    assert _violations(PORTS, APPLICATION_PACKAGE, INFRASTRUCTURE, GRAPH) == []


def test_production_code_never_imports_test_doubles_or_test_frameworks() -> None:
    """No production module may import the mock MCP double, pytest, or test packages."""
    assert _violations(PACKAGE_ROOT, "pytest", "tests", MOCK_MCP) == []


def test_canonical_tool_contract_is_production_owned() -> None:
    """The canonical MCP tool contract lives in the production domain layer."""
    contract = PACKAGE_ROOT / "domain" / "tool_contract.py"
    assert contract.is_file()

    source = contract.read_text(encoding="utf-8")
    assert "CANONICAL_TOOL_NAMES" in source
    assert "CANONICAL_TOOL_DEFINITIONS" in source


def test_mock_mcp_consumes_the_production_contract() -> None:
    """The test double must import the production contract instead of owning it."""
    source = (PACKAGE_ROOT / "infrastructure" / "adapters" / "mock_mcp.py").read_text(
        encoding="utf-8"
    )

    assert "from support_agent_orchestrator.domain.tool_contract import" in source
    assert "_build_canonical_schemas" not in source


def test_canonical_tool_schemas_are_defined_exactly_once() -> None:
    """No module outside the production contract may construct canonical schemas."""
    defining_modules = sorted(
        path.name
        for path in _module_files(PACKAGE_ROOT)
        if "CanonicalToolDefinition(" in path.read_text(encoding="utf-8")
    )

    assert defining_modules == ["tool_contract.py"]
