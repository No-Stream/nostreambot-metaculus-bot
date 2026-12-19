import json

import pytest

from metaculus_bot.research.agentic.peer_transcript import render_peer_transcript


@pytest.mark.parametrize("private", ["{bad 0.123", json.dumps({"posterior_prob": 0.123})])
def test_private_channels_and_visible_forecast_are_withheld(private):
    evidence = "Attributed 44%."
    visible = evidence + ' My guess is 38%.\n```json\n{"bin_probs":{"yes":.44}}\n```'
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
    assert peer.index(evidence) < peer.index("query") < peer.index("error 404") < peer.index("correction")
    assert all(x not in peer for x in [private, "hidden", "secret", "brief", "instruction", "38%", ".44"])


@pytest.mark.parametrize(
    "disclosure",
    [
        'Here is my answer {"posterior_prob":0.38417} after research.',
        '```json\n{"option_probs":{"A":0.38417, "B":0.61583}}\n```',
        '```json\n{"declared_percentiles":{"0.5":0.38417',
        'STRUCTURED FORECAST\n```json\n{"question_type":"numeric","prob_above_upper_bound":0.38417}',
        '```json STRUCTURED FORECAST\n{"question_type":"numeric","prob_above_upper_bound":0.38417}\n```',
        "My central expectation is a decline. That puts the median at 0.38417.",
        "My forecast is 0.38417.",
    ],
)
def test_redacts_forecast_without_dropping_evidence_or_later_messages(disclosure):
    before = 'Agency estimate 44%.\n```json\n{"rate":14.93}\n```'
    after = "The historical median was 0.63."
    messages = [
        {"role": "assistant", "content": f"{before}\n{disclosure}\n{after}"},
        {"role": "assistant", "content": "next turn"},
    ]
    peer = render_peer_transcript(messages)
    assert peer.index(before) < peer.index(after) < peer.index("next turn")
    assert "0.38417" not in peer


def test_tool_disclosure_preserves_other_calls_and_results():
    calls = [
        {
            "id": "calc",
            "function": {"name": "run_python", "arguments": json.dumps({"code": "posterior_prob = 0.38417"})},
        },
        {"id": "fetch", "function": {"name": "fetch", "arguments": "source"}},
    ]
    peer = render_peer_transcript(
        [
            {"role": "assistant", "tool_calls": calls},
            {"role": "tool", "name": "run_python", "tool_call_id": "calc", "content": "0.38417"},
            {"role": "tool", "name": "fetch", "tool_call_id": "fetch", "content": "series"},
        ]
    )
    assert peer.index("calc") < peer.index("source") < peer.index("series")
    assert "0.38417" not in peer


def test_source_opinion_survives_and_interrupted_distribution_stays_private():
    source = 'Analyst: "My estimate is 43%."'
    peer = render_peer_transcript(
        [
            {"role": "tool", "name": "fetch", "tool_call_id": "source", "content": source},
            {"role": "assistant", "content": 'Updated series.\n```json\n{"declared_percentiles": {\n "0.5": 11.182'},
            {"role": "user", "content": "interruption"},
        ]
    )
    assert peer.index(source) < peer.index("Updated series.") < peer.index("interruption")
    assert "11.182" not in peer


@pytest.mark.parametrize(
    "statement",
    [
        "**Final probability:** 37.82%.",
        "After adjusting, 37.82% is my final probability.",
        "Our median is 37.82.",
        "I assign a 37.82% probability to YES.",
        "My forecast is 37.82%.",
    ],
)
def test_forecast_labels_before_and_after_values_preserve_adjacent_evidence(statement):
    observed = "The published rate is 18.7%."
    correction = "The prior release was revised."
    message = {"role": "assistant", "content": f"{observed} {statement} {correction}"}
    peer = render_peer_transcript([message])
    assert "37.82" not in peer
    assert peer.index(observed) < peer.index(correction)


@pytest.mark.parametrize(
    "evidence",
    [
        "Market YES probability: 41%.",
        "The final answer keys were published on 21 May.",
        "The department released its final forecast on 18 June.",
        "NOAA's final forecast summary puts the index at 2.1.",
        "Our estimate of the surveyed area was 275 square miles.",
        "The author said 'I predict a 3% increase.'",
        "> Fuel costs increased last month. Prices in our forecast average $3.80.",
        "> I assign an 8% probability to this release.",
        "Source tables include final median forecasts for each expert.",
        "My estimate of the sample size is 347.",
        "Across 36 comparable weeks the median was 12.8.",
        "A 30% rise from 5 would imply 6.5.",
        "The published forecast puts the annual growth rate at 6%.",
        'The survey quoted a respondent: "My forecast is 20%."',
    ],
)
def test_attribution_and_conditional_arithmetic_survive(evidence):
    assert evidence in render_peer_transcript([{"role": "assistant", "content": evidence}])


def test_parallel_tail_estimates_stay_private_but_scenario_data_survive():
    content = (
        "Upside requires a doubling. I\u2019d put it at 3%.\n"
        "Downside requires a collapse, also a few percent.\n"
        "Reported annual growth was 17%."
    )
    peer = render_peer_transcript([{"role": "assistant", "content": content}])
    assert "3%" not in peer
    assert "a few percent" not in peer
    assert "17%" in peer
    assert "Upside requires a doubling." in peer


def test_multiline_ballot_and_directional_answer_preserve_source_assessment():
    messages = [
        {
            "role": "assistant",
            "content": "**My current probability-weighted answer: yes, slight lean.** The index rose 3%.",
        },
        {
            "role": "assistant",
            "content": "For this question, I would forecast:\n\n**Yes: 61\u201372%**  \n**No: 28\u201339%**\n\n"
            "**Official outlook, not my forecast:** The source expects an increase of 10%.",
        },
    ]
    peer = render_peer_transcript(messages)
    assert "slight lean" not in peer
    assert "61\u201372%" not in peer
    assert "28\u201339%" not in peer
    assert "3%" in peer
    assert "10%" in peer


def test_personal_forecast_table_does_not_hide_an_unrelated_observed_table():
    evidence = "| Date | Observed |\n|---|---|\n| Jan | 24 |"
    ballot = "| Month | Estimate |\n|---|---|\n| Feb | 28.42 |\n| Mar | 29.06 |"
    content = f"My forecast for the next months is:\n\n{ballot}\n\nOfficial values:\n{evidence}"
    peer = render_peer_transcript([{"role": "assistant", "content": content}])
    assert "28.42" not in peer
    assert "29.06" not in peer
    assert evidence in peer


@pytest.mark.parametrize("heading", ["*Final Prediction*", "*Forecaster 1*", "*Forecaster 2 (member)*"])
def test_displayed_member_forecast_is_private_inside_research_only(heading):
    content = (
        f"{heading}: Probability distribution:\n- 10.00% chance of value below 3.25\n- 90.00% chance of value below 7.8"
    )
    peer = render_peer_transcript([{"role": "assistant", "content": content}])
    assert "3.25" not in peer
    assert "7.8" not in peer


def test_private_estimate_in_search_arguments_does_not_reach_peers():
    query = "Check whether my prediction of 37.82% is plausible"
    call = {"id": "check", "function": {"name": "search_web", "arguments": json.dumps({"query": query})}}
    peer = render_peer_transcript(
        [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "name": "search_web", "tool_call_id": "check", "content": query},
            {"role": "assistant", "content": "Observed rate 20%."},
        ]
    )
    assert "37.82" not in peer
    assert peer.index("check") < peer.index("20%")


@pytest.mark.parametrize(
    "evidence",
    [
        "If the time remaining doubled, my probability would rise to 28%.",
        "The main challenge to my forecast is the new 6.4% survey.",
        "The status quo lies around the 40th percentile of my distribution.",
        "I lowered my forecast after 15 more sites reported.",
        "This would put my estimate above the 2022 peak.",
        "My forecast depends on whether output clears 40 units.",
    ],
)
def test_mentioning_a_forecast_preserves_evidence(evidence):
    assert evidence in render_peer_transcript([{"role": "assistant", "content": evidence}])


@pytest.mark.parametrize(
    "answer",
    [
        "My median of 31.72",
        "I put the probability at 31.72%",
        "I predict 31.72%",
        "My final probability is 31.72%",
    ],
)
def test_answer_with_a_separate_reason_keeps_the_reason(answer):
    reason = "the survey rose from 12% to 18%."
    peer = render_peer_transcript([{"role": "assistant", "content": f"{answer} because {reason}"}])
    assert "31.72" not in peer
    assert reason in peer


@pytest.mark.parametrize(
    "answer",
    [
        "I forecast a median of about 24.18, with an interval of 12 to 32.",
        "I'm shifting my median down to 24.18 after the release.",
        "I predict a 24.18% chance.",
        "I would put the probability at 24.18%.",
    ],
)
def test_concrete_personal_point_estimates_are_private(answer):
    peer = render_peer_transcript([{"role": "assistant", "content": answer}])
    assert "24.18" not in peer


@pytest.mark.parametrize("name", ["read_document", "search_news", "search_web", "fetch"])
def test_source_ballots_survive_even_when_the_researcher_discloses_an_answer(name):
    source = 'Survey analyst: "My forecast is 45%."\n```json\n{"posterior_prob":0.45}\n```'
    url = "https://example.org/declared_percentiles"
    query = "Check my prediction of 37.82%"
    arguments = {"url": url} if name in {"fetch", "read_document"} else {"query": query}
    if name == "read_document":
        arguments["ask"] = query
    call = {"id": "source", "function": {"name": name, "arguments": json.dumps(arguments)}}
    peer = render_peer_transcript(
        [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "name": name, "tool_call_id": "source", "content": source},
        ]
    )
    assert source in peer
    assert "37.82" not in peer
    if "url" in arguments:
        assert url in peer


def test_quoted_source_block_preserves_structured_answer_beside_private_forecast():
    quote = '> Published distribution\n> ```json\n> {"option_probs": {"A":0.43, "B":0.57}}\n> ```'
    peer = render_peer_transcript([{"role": "assistant", "content": f"{quote}\nMy prediction is 37.82%."}])
    assert quote in peer
    assert "37.82" not in peer


def test_python_reading_source_probability_column_keeps_results():
    code = 'print(data["posterior_prob"].mean())'
    call = {"id": "table", "function": {"name": "run_python", "arguments": json.dumps({"code": code})}}
    peer = render_peer_transcript(
        [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "name": "run_python", "tool_call_id": "table", "content": "0.4712"},
        ]
    )
    assert "0.4712" in peer
    assert json.dumps({"code": code}) in peer


@pytest.mark.parametrize(
    "context",
    [
        "If the deadline were a week earlier, I would forecast 42%.",
        "A longer window would raise my estimate to 45%.",
        "The risk to my forecast is this:",
        "**Final distribution reasoning:**",
    ],
)
def test_scenario_analysis_and_empty_headings_stay_visible(context):
    peer = render_peer_transcript([{"role": "assistant", "content": context}])
    assert context in peer


def test_empty_answer_heading_does_not_expose_its_ballot():
    heading = "**My final probabilities:**"
    peer = render_peer_transcript([{"role": "assistant", "content": heading + "\nYes: 63%\nNo: 37%"}])
    assert heading in peer
    assert "63%" not in peer
    assert "37%" not in peer


def test_conditional_magnitude_does_not_hide_a_personal_tail_assignment():
    text = "That would require a doubling, which I'd put at 2.31%. Below zero, also a few percent."
    peer = render_peer_transcript([{"role": "assistant", "content": text}])
    assert "2.31%" not in peer
    assert "a few percent" not in peer


@pytest.mark.parametrize(
    ("answer", "private_value"),
    [
        ("My forecast, as given earlier, is ≤9: 0.80, 10 or 11: 0.07, 12 or 13: 0.07.", "0.80"),
        ("My current prediction, after checking the filings, is 0.71.", "0.71"),
        ("I put the chance of Yes at roughly one in seven.", "one in seven"),
        ("After checking the live page and recent events, I am at about 8%.", "8%"),
        ("I'm at about 8%.", "8%"),
        ("My odds are roughly 1:11.", "1:11"),
        ("That is odds of roughly 1:11.", "1:11"),
        ("Odds of one in seven.", "one in seven"),
        ("Roughly 8 out of 100 times, this setup ends with the dataset at 2,500 or more by Jan 10.", "8 out of 100"),
        ("My starting base rate was roughly 40%.", "40%"),
        ("My prior base rate was about 70\u201375%, given November's tempo.", "70\u201375%"),
        ("My base rate for a first flight in a 12-day window with no announced date is about 1%.", "1%"),
        ("After the research I am moving to about 80%, because the vote passed.", "80%"),
        ("**Calibration:** My base rate from the run-rate was about 10%.", "10%"),
        ("I put the median near 196, with a 5\u201395% range of about 168 to 224.", "196"),
        (
            "My estimate is a central minimum near \u221253 °C, with a lower tail reaching the low \u221260s.",
            "\u221253",
        ),
        ("My rough estimate is about a 10\u201315% chance of an update before resolution.", "10\u201315%"),
        ("I estimate a 6% probability that the ACP reduces combined daily slots with effect before 2027.", "6%"),
        ("My forecast is that neither city has service on December 31.", "neither city"),
    ],
)
def test_personal_prose_forecasts_are_withheld(answer, private_value):
    observed = 'Its "Dead and missing by year" chart shows 2026 = 2,325 (the 3 November snapshot had 2,045).'
    peer = render_peer_transcript([{"role": "assistant", "content": f"{answer} {observed}"}])
    assert private_value not in peer
    assert observed in peer


@pytest.mark.parametrize(
    "evidence",
    [
        "The poll shows 40%.",
        "8 out of 100 patients recovered.",
        "The event occurred 8 out of 100 times in the trial.",
        "The bookmaker quoted odds of roughly 1:11.",
        "My estimate is based on a poll showing 40% support.",
        "I am looking at a poll showing 40% support.",
        'The analyst wrote: "I put the chance of Yes at roughly one in seven."',
        "Adding only the three Mediterranean routes gives **2,034**, or **81.4% of 2,500**.",
        "The combined allocation is 34 slots.",
    ],
)
def test_observed_numbers_remain_visible(evidence):
    assert evidence in render_peer_transcript([{"role": "assistant", "content": evidence}])
