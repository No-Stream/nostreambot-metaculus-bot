"""Project visible messages once. Never inspect the contents for forecast-like text."""

from typing import Any

from metaculus_bot.research.agentic.tool_schemas import PRIVATE_FORECAST


def render_peer_transcript(messages: list[dict[str, Any]], initial_files: str = "") -> str:
    parts = [initial_files.strip()] if initial_files else []
    for index, message in enumerate(messages):
        role = message["role"]
        content = message.get("content")
        if role == "assistant":
            if content:
                parts.append(f"### Researcher\n{content}")
            for call in message.get("tool_calls") or []:
                function = call["function"]
                if function["name"] != PRIVATE_FORECAST:
                    parts.append(f"### Tool call: {function['name']} ({call['id']})\n{function['arguments']}")
        elif role == "tool" and message.get("name") != PRIVATE_FORECAST:
            parts.append(f"### Tool result: {message.get('name', '')} ({message['tool_call_id']})\n{content}")
        elif role == "user" and isinstance(content, list):
            parts.extend(f"Image {block['image_id']}" for block in content if block["type"] == "image_reference")
        elif role == "user" and index > 1:
            parts.append(f"### Research status\n{content}")
    return "## Research agent transcript\n\n" + "\n\n".join(parts) if parts else ""
