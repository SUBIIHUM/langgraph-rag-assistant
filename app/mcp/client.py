import argparse
import asyncio
import json
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from app.core.config import get_settings

DEFAULT_MCP_URL = "http://127.0.0.1:8001/mcp"


async def call_mcp_tool(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    server_url: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    resolved_url = server_url or settings.mcp_server_url

    async with streamable_http_client(resolved_url) as (
        read_stream,
        write_stream,
        _,
    ):
        async with ClientSession(
            read_stream,
            write_stream,
        ) as session:
            await session.initialize()

            result = await session.call_tool(
                tool_name,
                arguments=arguments or {},
            )

            if result.isError:
                error_messages = [
                    getattr(item, "text", "")
                    for item in result.content
                    if getattr(item, "text", "")
                ]
                message = "; ".join(error_messages) or "Unknown MCP error."
                raise RuntimeError(message)

            if result.structuredContent is not None:
                return dict(result.structuredContent)

            for item in result.content:
                text = getattr(item, "text", None)

                if not text:
                    continue

                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    return {"text": text}

                if isinstance(parsed, dict):
                    return parsed

            return {}


async def search_documents_via_mcp(
    query: str,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    settings = get_settings()

    payload = await call_mcp_tool(
        tool_name="search_indexed_documents",
        arguments={
            "query": query,
            "top_k": top_k or settings.retrieval_top_k,
        },
    )

    results = payload.get("results", [])

    if not isinstance(results, list):
        raise TypeError("MCP search response contains invalid results.")

    return [dict(result) for result in results if isinstance(result, dict)]


async def list_tools(server_url: str) -> None:
    async with streamable_http_client(server_url) as (
        read_stream,
        write_stream,
        _,
    ):
        async with ClientSession(
            read_stream,
            write_stream,
        ) as session:
            await session.initialize()
            response = await session.list_tools()

            for tool in response.tools:
                print(f"- {tool.name}")

                if tool.description:
                    print(f"  {tool.description}")


async def call_tool_cli(
    server_url: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> None:
    result = await call_mcp_tool(
        tool_name=tool_name,
        arguments=arguments,
        server_url=server_url,
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test the RAG MCP server.",
    )

    parser.add_argument(
        "--url",
        default=DEFAULT_MCP_URL,
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    subparsers.add_parser("list-tools")

    call_parser = subparsers.add_parser("call")
    call_parser.add_argument("tool_name")
    call_parser.add_argument(
        "--arguments",
        default="{}",
    )

    return parser.parse_args()


async def async_main() -> None:
    arguments = parse_arguments()

    if arguments.command == "list-tools":
        await list_tools(arguments.url)
        return

    tool_arguments = json.loads(arguments.arguments)

    if not isinstance(tool_arguments, dict):
        raise ValueError("--arguments must contain a JSON object.")

    await call_tool_cli(
        server_url=arguments.url,
        tool_name=arguments.tool_name,
        arguments=tool_arguments,
    )


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
