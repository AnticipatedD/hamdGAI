"""Offline unit tests and discovery utilities for Azure AI Foundry toolbox integrations."""

from __future__ import annotations

import logging
import os
import sys
import types
from typing import Any, Protocol
import pytest


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("hamdgai.tests.toolbox")

DEFAULT_OFFLINE_ENDPOINT = "https://offline-foundry.local/api/projects/default"
DEFAULT_TOOLS: list[dict[str, Any]] = [
    {"type": "mcp", "server_label": "rocm-search-tool"},
    {"type": "openapi", "server_label": "vector-index-tool"},
]


class ToolboxesAPI(Protocol):
    """Protocol for client tool listing operations."""

    def list_tools(self) -> list[dict[str, Any]]:
        """Return configured tools."""


class TelemetryAPI(Protocol):
    """Protocol for client telemetry operations."""

    def get_connections(self) -> list[dict[str, str]]:
        """Return configured connections."""


class ToolboxProjectClient(Protocol):
    """Protocol for project clients used by toolbox verification."""

    toolboxes: ToolboxesAPI
    telemetry: TelemetryAPI


class OfflineToolboxes:
    """Deterministic in-memory toolboxes implementation for offline testing."""

    def __init__(self, tools: list[dict[str, Any]] | None = None) -> None:
        self._tools = list(tools) if tools is not None else list(DEFAULT_TOOLS)

    def list_tools(self) -> list[dict[str, Any]]:
        return list(self._tools)


class OfflineTelemetry:
    """Deterministic in-memory telemetry implementation for offline testing."""

    def __init__(self, connections: list[dict[str, str]] | None = None) -> None:
        self._connections = (
            list(connections)
            if connections is not None
            else [{"id": "conn_offline_001", "name": "Offline AI Search Connection"}]
        )

    def get_connections(self) -> list[dict[str, str]]:
        return list(self._connections)


class OfflineAIProjectClient:
    """Offline stand-in for AIProjectClient requiring zero network or cloud credentials."""

    def __init__(
        self,
        endpoint: str = DEFAULT_OFFLINE_ENDPOINT,
        credential: Any = None,
        tools: list[dict[str, Any]] | None = None,
        connections: list[dict[str, str]] | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.credential = credential if credential is not None else {"mode": "offline"}
        self.toolboxes = OfflineToolboxes(tools=tools)
        self.telemetry = OfflineTelemetry(connections=connections)


class OfflineCredential:
    """Offline credential stand-in that never queries cloud metadata endpoints."""

    def __init__(self, token: str = "offline-test-token") -> None:
        self.token = token


def build_offline_project_client(
    endpoint: str = DEFAULT_OFFLINE_ENDPOINT,
    tools: list[dict[str, Any]] | None = None,
) -> OfflineAIProjectClient:
    """Construct an offline client with fallback defaults."""
    return OfflineAIProjectClient(
        endpoint=endpoint or DEFAULT_OFFLINE_ENDPOINT,
        credential=OfflineCredential(),
        tools=tools,
    )


def verify_and_test_toolbox(
    client: ToolboxProjectClient | None = None,
    client_factory: Any = None,
    credential_factory: Any = None,
) -> list[dict[str, Any]]:
    """Inspect deployed tools via an injected client or injectable offline/test factories."""
    try:
        resolved_client = client
        if resolved_client is None:
            endpoint = os.environ.get("AZURE_AI_FOUNDRY_ENDPOINT", "").strip()
            if not endpoint:
                raise ValueError("AZURE_AI_FOUNDRY_ENDPOINT environment variable is missing")

            factory = client_factory if client_factory is not None else OfflineAIProjectClient
            cred_factory = (
                credential_factory if credential_factory is not None else OfflineCredential
            )
            resolved_client = factory(endpoint=endpoint, credential=cred_factory())

        deployed_tools = resolved_client.toolboxes.list_tools()
        if not isinstance(deployed_tools, list) or not deployed_tools:
            logger.info("No deployed tools returned; returning empty list fallback.")
            return []

        return list(deployed_tools)
    except ValueError:
        logger.error("Missing required AZURE_AI_FOUNDRY_ENDPOINT configuration.")
        raise
    except Exception as exc:
        logger.exception("Toolbox verification failed: %s", exc)
        return []


def _install_stub_azure_modules(monkeypatch: pytest.MonkeyPatch, captured: dict[str, Any]) -> None:
    """Register synthetic azure.identity and azure.ai.projects modules in sys.modules."""
    identity_mod = types.ModuleType("azure.identity")
    projects_mod = types.ModuleType("azure.ai.projects")
    azure_pkg = types.ModuleType("azure")

    class StubDefaultAzureCredential:
        """Offline stub credential."""

        def __init__(self) -> None:
            captured["credential_created"] = True

    class StubAIProjectClient:
        """Offline stub project client."""

        def __init__(self, endpoint: str, credential: Any) -> None:
            captured["endpoint"] = endpoint
            captured["credential"] = credential
            self.toolboxes = OfflineToolboxes()
            self.telemetry = OfflineTelemetry()

    identity_mod.DefaultAzureCredential = StubDefaultAzureCredential  # type: ignore[attr-defined]
    projects_mod.AIProjectClient = StubAIProjectClient  # type: ignore[attr-defined]
    azure_pkg.identity = identity_mod  # type: ignore[attr-defined]
    azure_pkg.ai = types.SimpleNamespace(projects=projects_mod)

    monkeypatch.setitem(sys.modules, "azure", azure_pkg)
    monkeypatch.setitem(sys.modules, "azure.identity", identity_mod)
    monkeypatch.setitem(sys.modules, "azure.ai.projects", projects_mod)


def test_azure_toolbox_discovery_offline() -> None:
    """Verify connection retrieval using an offline client without live SDK calls."""
    offline_client = OfflineAIProjectClient(
        connections=[{"id": "conn_123", "name": "Azure AI Search Connection"}]
    )
    connections = offline_client.telemetry.get_connections()

    assert len(connections) == 1
    assert connections[0]["name"] == "Azure AI Search Connection"


def test_verify_and_test_toolbox_execution() -> None:
    """Verify toolbox listing execution path with injected offline client."""
    offline_client = build_offline_project_client(tools=DEFAULT_TOOLS)
    tools = verify_and_test_toolbox(client=offline_client)

    assert len(tools) == 2
    assert tools[0]["server_label"] == "rocm-search-tool"
    assert tools[1]["type"] == "openapi"


def test_verify_and_test_toolbox_missing_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure ValueError is raised if AZURE_AI_FOUNDRY_ENDPOINT is missing."""
    monkeypatch.delenv("AZURE_AI_FOUNDRY_ENDPOINT", raising=False)

    with pytest.raises(ValueError, match="AZURE_AI_FOUNDRY_ENDPOINT environment variable is missing"):
        verify_and_test_toolbox(client=None)


def test_verify_and_test_toolbox_stubbed_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify endpoint resolution using synthetic offline factories with zero live network access."""
    captured: dict[str, Any] = {}
    _install_stub_azure_modules(monkeypatch, captured)
    monkeypatch.setenv("AZURE_AI_FOUNDRY_ENDPOINT", DEFAULT_OFFLINE_ENDPOINT)

    tools = verify_and_test_toolbox(
        client=None,
        client_factory=sys.modules["azure.ai.projects"].AIProjectClient,
        credential_factory=sys.modules["azure.identity"].DefaultAzureCredential,
    )

    assert captured.get("endpoint") == DEFAULT_OFFLINE_ENDPOINT
    assert captured.get("credential_created") is True
    assert len(tools) == 2


def test_verify_and_test_toolbox_empty_fallback() -> None:
    """Verify safe fallback to an empty list when no tools are registered."""
    offline_client = build_offline_project_client(tools=[])
    assert verify_and_test_toolbox(client=offline_client) == []


if __name__ == "__main__":
    try:
        offline_results = verify_and_test_toolbox(client=build_offline_project_client())
        logger.info("Offline toolbox check succeeded with %d tools.", len(offline_results))
    except Exception as err:
        logger.exception("Offline toolbox check failed: %s", err)
