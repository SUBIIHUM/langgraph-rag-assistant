import argparse
import asyncio
import json
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


DEFAULT_MCP_URL = "http://127.0.0.1:8001/mcp"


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


async def call_tool(
    server_url: str,
    tool_name: str,
    arguments: dict[str, Any],
) -> None:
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

            result = await session.call_tool(
                tool_name,
                arguments=arguments,
            )

            if result.structuredContent is not None:
                print(
                    json.dumps(
                        result.structuredContent,
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return

            for content in result.content:
                text = getattr(content, "text", None)

                if text:
                    print(text)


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

    subparsers.add_parser(
        "list-tools",
        help="List available MCP tools.",
    )

    call_parser = subparsers.add_parser(
        "call",
        help="Call an MCP tool.",
    )
    call_parser.add_argument("tool_name")
    call_parser.add_argument(
        "--arguments",
        default="{}",
        help="JSON object containing tool arguments.",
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

    await call_tool(
        server_url=arguments.url,
        tool_name=arguments.tool_name,
        arguments=tool_arguments,
    )


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()