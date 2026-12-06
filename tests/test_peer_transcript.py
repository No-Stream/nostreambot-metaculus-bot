import json

from metaculus_bot.research.agentic.dispatch import DUPLICATE_CALL_WARNING
from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


class TestPeerTranscript:
    def test_deduplicates_internal_bookkeeping_and_rejected_calls(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "A useful research note.",
                "tool_calls": [
                    {"id": "plan", "function": {"name": "set_research_plan", "arguments": '{"gaps": []}'}},
                    {"id": "findings", "function": {"name": "record_findings", "arguments": '{"findings": []}'}},
                    {"id": "finish", "function": {"name": "conclude", "arguments": '{"summary": "done"}'}},
                    {"id": "duplicate", "function": {"name": "search_web", "arguments": '{"query": "same"}'}},
                    {
                        "id": "plan_gate",
                        "function": {"name": "fetch_url", "arguments": '{"url": "https://example.com"}'},
                    },
                    {"id": "fetch", "function": {"name": "search_web", "arguments": '{"query": "new"}'}},
                    {"id": "python", "function": {"name": "run_python", "arguments": '{"code": "print(42)"}'}},
                ],
            },
            {"role": "tool", "tool_call_id": "plan", "content": "plan accepted"},
            {"role": "tool", "tool_call_id": "findings", "content": "findings banked"},
            {"role": "tool", "tool_call_id": "finish", "content": "conclusion saved"},
            {
                "role": "tool",
                "tool_call_id": "earlier",
                "name": "search_web",
                "content": "tool: search_web\nstatus: ok\nmethod: search\n\nsource result",
            },
            {
                "role": "tool",
                "tool_call_id": "duplicate",
                "name": "search_web",
                "content": f"tool: search_web\nstatus: ok\nmethod: search\n\nsource result{DUPLICATE_CALL_WARNING}",
            },
            {
                "role": "tool",
                "tool_call_id": "plan_gate",
                "name": "fetch_url",
                "content": "tool: fetch_url\nstatus: error\nmethod: internal\n\nrejected",
            },
            {
                "role": "tool",
                "tool_call_id": "fetch",
                "name": "search_web",
                "content": "tool: search_web\nstatus: ok\nmethod: search\n\nsource result",
            },
            {
                "role": "tool",
                "tool_call_id": "python",
                "name": "run_python",
                "content": "tool: run_python\nstatus: ok\nmethod: python\n\n42",
            },
        ]

        rendered = render_peer_transcript(messages)

        assert "A useful research note." in rendered
        assert "### Tool call: set_research_plan" in rendered
        assert '{"query": "new"}' in rendered
        assert "### Tool call: search_web" in rendered
        assert "source result" in rendered
        assert "### Tool call: run_python" in rendered
        assert "42" in rendered
        assert "### Tool result: record_findings" not in rendered
        assert "### Tool result: conclude" not in rendered
        assert "### Tool result: fetch_url" not in rendered
        assert '{"query": "same"}' not in rendered
        assert DUPLICATE_CALL_WARNING not in rendered
        assert "### Tool call: record_findings" not in rendered
        assert "### Tool call: conclude" not in rendered
        assert "### Tool call: fetch_url" not in rendered

    def test_removes_pmf_forecast_json_from_visible_notes(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": 'Before\n```json\n{"question_type":"pmf","bin_probs":{"0-1":0.4,"1-2":0.6}}\n```\nAfter',
            }
        ]

        rendered = render_peer_transcript(messages)

        assert "Before" in rendered
        assert "After" in rendered
        assert "bin_probs" not in rendered

    def test_removes_pmf_structured_forecast_block(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": 'Context\n\nSTRUCTURED FORECAST\n```json\n{"question_type":"pmf","bin_probs":{"0-1":0.4,"1-2":0.6}}\n```\n\nMore context',
            }
        ]

        rendered = render_peer_transcript(messages)

        assert "Context" in rendered
        assert "More context" in rendered
        assert "bin_probs" not in rendered

    def test_preserves_research_and_removes_forecast_and_thinking(self) -> None:
        plan = {
            "dry_run_forecast": {"declared_percentiles": [987654321]},
            "gaps": ["find GDP"],
            "assumptions": ["trend"],
        }
        messages = [
            {"role": "system", "content": "system secret"},
            {"role": "user", "content": "brief secret"},
            {
                "role": "assistant",
                "content": "Visible notes",
                "reasoning_content": "hidden reasoning",
                "tool_calls": [
                    {"function": {"name": "set_research_plan", "arguments": json.dumps(plan)}},
                    {"function": {"name": "run_python", "arguments": '{"code":"print(7 * 8)"}'}},
                ],
            },
            {"role": "tool", "name": "run_python", "content": "source statistic 37; computed result 56"},
            {
                "role": "assistant",
                "content": 'Findings here\n\nSTRUCTURED FORECAST\n```json\n{"posterior_prob": 0.87654321}\n```\nMore notes',
            },
        ]
        rendered = render_peer_transcript(messages)
        for expected in (
            "Visible notes",
            "find GDP",
            "trend",
            "print(7 * 8)",
            "source statistic 37; computed result 56",
            "Findings here",
            "More notes",
        ):
            assert expected in rendered
        for excluded in ("987654321", "0.87654321", "hidden reasoning", "system secret", "brief secret"):
            assert excluded not in rendered
        assert messages[2]["tool_calls"][0]["function"]["arguments"] == json.dumps(plan)

    def test_empty_for_no_visible_research(self) -> None:
        assert render_peer_transcript([{"role": "user", "content": "brief"}]) == ""

    def test_unlabelled_forecast_fence_is_removed_without_dropping_other_json(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": 'before\n```json\n{"source_count": 3}\n```\n```json\n{"question_type":"binary","posterior_prob":0.123456789}\n```\nafter',
            }
        ]
        rendered = render_peer_transcript(messages)
        assert '"source_count": 3' in rendered
        assert "0.123456789" not in rendered
        assert "before" in rendered
        assert "after" in rendered

    def test_malformed_plan_arguments_are_left_out(self) -> None:
        messages = [
            {
                "role": "assistant",
                "content": "Planning.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "set_research_plan",
                            "arguments": '{"dry_run_forecast": "0.73", "gaps": [',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "name": "set_research_plan",
                "content": "Rejected: invalid JSON.",
            },
        ]
        rendered = render_peer_transcript(messages)
        assert "0.73" not in rendered
        assert "Rejected: invalid JSON." in rendered

    def test_untagged_forecast_and_code_fences(self) -> None:
        messages = [{"role": "assistant", "content": '```\n{"posterior_prob": 0.73}\n```\n```\nprint(42)\n```'}]
        rendered = render_peer_transcript(messages)
        assert "0.73" not in rendered
        assert "print(42)" in rendered

    def test_successful_duplicate_retry_is_kept(self) -> None:
        messages = [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "first", "function": {"name": "fetch", "arguments": "{}"}},
                    {"id": "retry", "function": {"name": "fetch", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "first", "name": "fetch", "content": "timeout"},
            {"role": "tool", "tool_call_id": "retry", "name": "fetch", "content": "success" + DUPLICATE_CALL_WARNING},
        ]
        rendered = render_peer_transcript(messages)
        assert "timeout" in rendered
        assert "success" in rendered
        assert DUPLICATE_CALL_WARNING not in rendered
        assert rendered.count("### Tool call: fetch") == 2

    def test_repeated_identical_result_is_dropped_despite_different_budget_lines(self) -> None:
        body = "tool: fetch\nstatus: ok\nmethod: direct\n\npage text"
        messages = [
            {"role": "assistant", "tool_calls": [_call("first", "fetch", {"url": "https://example.com"})]},
            {
                "role": "tool",
                "tool_call_id": "first",
                "name": "fetch",
                "content": body + "\n[budget: 300s remaining, 1/14 tool calls used, 2/30 turns used]",
            },
            {"role": "assistant", "tool_calls": [_call("again", "fetch", {"url": "https://example.com"})]},
            {
                "role": "tool",
                "tool_call_id": "again",
                "name": "fetch",
                "content": body
                + DUPLICATE_CALL_WARNING
                + "\n[budget: 250s remaining, 2/14 tool calls used, 3/30 turns used]",
            },
        ]
        rendered = render_peer_transcript(messages)
        assert rendered.count("page text") == 1
        assert "[budget:" not in rendered
