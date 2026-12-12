import json

import pytest

from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript


@pytest.mark.parametrize("private", ["{bad 0.123", json.dumps({"posterior_prob": 0.123})])
def test_only_private_channels_are_withheld(private):
    visible = """Attributed 44%. My guess is 38%.
```json
{"bin_probs":{"yes":.44}}
```"""
    messages = [
        {"role": "system", "content": "instruction"},
        {"role": "user", "content": "brief"},
        {
            "role": "assistant",
            "content": visible,
            "thinking_blocks": ["secret"],
            "tool_calls": [
                {"id": "prior", "function": {"name": "private_forecast", "arguments": private}},
                {"id": "search", "function": {"name": "fetch", "arguments": "query"}},
            ],
        },
        {"role": "tool", "name": "private_forecast", "tool_call_id": "prior", "content": "hidden"},
        {"role": "tool", "name": "fetch", "tool_call_id": "search", "content": "error 404"},
        {"role": "assistant", "content": "correction"},
    ]
    peer = render_peer_transcript(messages)
    assert peer.index(visible) < peer.index("query") < peer.index("error 404") < peer.index("correction")
    assert all(x not in peer for x in [private, "hidden", "secret", "brief", "instruction"])
