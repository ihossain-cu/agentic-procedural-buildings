"""MCP client used by the agents. The agents never import Blender code directly:
every build, render, comparison and export goes through the MCP server."""

from __future__ import annotations

import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import Client, StdioServerParameters

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ToolCallError(RuntimeError):
    pass


class McpTools:
    def __init__(self, client: Client):
        self.client = client

    async def list(self) -> list[str]:
        return [t.name for t in (await self.client.list_tools()).tools]

    async def call(self, name: str, arguments: dict) -> dict:
        result = await self.client.call_tool(name, arguments)
        text = "".join(getattr(c, "text", "") for c in result.content)
        if result.is_error:
            raise ToolCallError(f"{name} failed: {text}")
        if getattr(result, "structured_content", None):
            return dict(result.structured_content)
        return json.loads(text)

    @classmethod
    @asynccontextmanager
    async def stdio(cls, workspace: Path, read_roots: list[Path] | None = None):
        """Launch `python -m pba.mcp_server` as a subprocess and talk to it over stdio."""
        env = {
            **os.environ,
            "PBA_WORKSPACE": str(Path(workspace).resolve()),
            "PBA_READ_ROOTS": os.pathsep.join(str(Path(p).resolve()) for p in (read_roots or [])),
        }
        params = StdioServerParameters(
            command=sys.executable, args=["-m", "pba.mcp_server"], env=env, cwd=str(PROJECT_ROOT)
        )
        async with Client(params) as client:
            yield cls(client)

    @classmethod
    @asynccontextmanager
    async def in_process(cls, server):
        """Connect to an MCPServer instance in the same process (used by tests)."""
        async with Client(server) as client:
            yield cls(client)
