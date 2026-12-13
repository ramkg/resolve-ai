"""Tenant-scoped MCP diagnostics client wrapper enforcing allowlist, tenant_id, and timeouts."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from resolveai.config import get_settings
from resolveai.db.session import validate_tenant_id
from resolveai.mcp_server.diagnostics_server import mcp as diagnostics_mcp_server

ALLOWED_READONLY_TOOLS: frozenset[str] = frozenset(
    {
        "query_service_logs",
        "get_recent_deployments",
        "get_db_metrics",
    }
)


def _extract_json_from_mcp_result(raw_result: Any) -> dict[str, Any]:
    """Decode FastMCP or ClientSession tool result into a Python dict."""
    if isinstance(raw_result, str):
        return json.loads(raw_result)
    if isinstance(raw_result, tuple):
        # FastMCP.call_tool may return (content_list, structured_dict) in newer mcp SDK versions
        content_blocks = raw_result[0]
    elif hasattr(raw_result, "content"):
        content_blocks = raw_result.content
    elif isinstance(raw_result, list):
        content_blocks = raw_result
    else:
        raise TypeError(f"Unsupported MCP tool result type: {type(raw_result)!r}")

    for block in content_blocks:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            return json.loads(text)
    raise ValueError("MCP tool returned empty content")


class MCPDiagnosticsClient:
    """Scoped MCP client enforcing tenant_id, read-only tool allowlist, and call timeouts."""

    def __init__(
        self,
        *,
        tenant_id: str,
        timeout_seconds: float | None = None,
        use_stdio: bool = False,
    ) -> None:
        self.tenant_id = validate_tenant_id(tenant_id)
        settings = get_settings()
        self.timeout_seconds = timeout_seconds or settings.mcp_timeout_seconds
        self.use_stdio = use_stdio

    async def list_tools(self) -> list[str]:
        tools = await diagnostics_mcp_server.list_tools()
        return [t.name for t in tools]

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if tool_name not in ALLOWED_READONLY_TOOLS:
            raise PermissionError(
                f"Tool {tool_name!r} is not in read-only allowlist {sorted(ALLOWED_READONLY_TOOLS)}"
            )

        # Always override tenant_id with the client's authenticated tenant scope
        scoped_args = dict(arguments)
        scoped_args["tenant_id"] = self.tenant_id

        if self.use_stdio:
            return await asyncio.wait_for(
                self._call_over_stdio(tool_name, scoped_args),
                timeout=self.timeout_seconds * 2.0,
            )

        raw = await asyncio.wait_for(
            diagnostics_mcp_server.call_tool(tool_name, scoped_args),
            timeout=self.timeout_seconds,
        )
        return _extract_json_from_mcp_result(raw)

    async def _call_over_stdio(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "resolveai.mcp_server.diagnostics_server"],
        )
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                return _extract_json_from_mcp_result(result)

    async def query_service_logs(
        self,
        *,
        service: str,
        start_time: str,
        end_time: str,
        level_filter: str | None = None,
        keyword: str | None = None,
    ) -> dict[str, Any]:
        args: dict[str, Any] = {
            "service": service,
            "start_time": start_time,
            "end_time": end_time,
        }
        if level_filter is not None:
            args["level_filter"] = level_filter
        if keyword is not None:
            args["keyword"] = keyword
        return await self.call_tool("query_service_logs", args)

    async def get_recent_deployments(
        self,
        *,
        service: str,
        start_time: str,
        end_time: str,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "get_recent_deployments",
            {
                "service": service,
                "start_time": start_time,
                "end_time": end_time,
            },
        )

    async def get_db_metrics(
        self,
        *,
        service: str,
        start_time: str,
        end_time: str,
    ) -> dict[str, Any]:
        return await self.call_tool(
            "get_db_metrics",
            {
                "service": service,
                "start_time": start_time,
                "end_time": end_time,
            },
        )
