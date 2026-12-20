import pytest

from metaculus_bot.backtest.live.rigor.findings import (
    bank_findings,
    detachment_lint,
    render_findings,
    validate_findings,
)
from metaculus_bot.backtest.live.rigor.types import DeliveredEvidence, Finding, FindingSupport, RigorState


class TestDetachmentLint:
    @pytest.mark.parametrize("claim", ["Temperatures will likely be near average", "Snow is likely that day"])
    def test_unquoted_verbatim(self, claim):
        finding = Finding(claim=claim, source_url="https://weather.test", evidence_refs=["ev_1"])
        assert detachment_lint(finding)
        finding.supports.append(
            FindingSupport(
                source_url=finding.source_url,
                quote="will LIKELY\nbe or is likely that",
                retrieved_how="plain",
                content_origin="source_text",
                evidence_ref="ev_1",
            )
        )
        assert not detachment_lint(finding)

    def test_weather_phrase_ends_at_punctuation(self):
        finding = Finding(
            claim="Monday Dec 21 Rain showers LIKELY... (60% chance, outside the window)",
            source_url="https://weather.test",
            evidence_refs=["ev_100"],
        )
        assert detachment_lint(finding)
        finding.supports.append(
            FindingSupport(
                source_url=finding.source_url,
                quote="Rain showers likely before 1pm, then rain and snow showers likely between 1pm and 4pm, then snow showers likely after 4pm.",
                retrieved_how="plain",
                content_origin="source_text",
                evidence_ref="ev_100",
            )
        )
        assert not detachment_lint(finding)

    @pytest.mark.parametrize(
        ("claim", "quotes"),
        [
            pytest.param(
                "November 2026 24-Month Study Most Probable (A): Lake Mead Nov 2026 planned Glen release "
                "388 kAF, side inflow 91 kAF, evap 39, Hoover release 386 kAF, EOM 1039.51 ft/6944 kAF; Dec"
                " 2026: Glen 401, side inflow 70, evap 32, Hoover release 381 kAF (6.2 kcfs), EOM 1040.26 "
                "ft/6995 kAF, change in storage +51 kAF; Jan 2027 Hoover 440, EOM 1040.23.",
                ["Most Probable (A):"],
                id="47084-ev_42",
            ),
            pytest.param(
                "(A) Met Office long-range forecast (fetched 2026-12-07) for Tue 22 Dec - Tue 5 Jan: "
                "'Whilst confidence is low, an unsettled pattern is most favoured through the Christmas "
                "period... Temperatures will likely be near or slightly above average overall, especially "
                "in the south, with any colder interludes relatively short-lived. Towards and beyond New "
                "Year... increase the chance of colder conditions developing... more especially in the "
                "north, although this remains very uncertain.' For 12-21 Dec: transition to unsettled "
                "regime with mild temperatures from around mid-December most likely.",
                ["most likely."],
                id="47162-ev_4 ev_5 ev_2 ev_3",
            ),
            pytest.param(
                "Chicago Council analysis by former Mexican sherpa Julián Ventura (2 Dec 2026): the three-"
                "priority focus 'could facilitate an agreement in Miami around a Leaders' Declaration, it "
                "is likely that the United States will opt for a Chair's Statement ... which would not "
                "require consensus'; notes this has never happened at leaders' level. (C, expert opinion)",
                ["is likely that"],
                id="47190-ev_27",
            ),
            pytest.param(
                "PTI (8 Dec 2026): South African High Commissioner Anil Sooklal said 'You cannot have a "
                "consensus document from the forthcoming G20 summit, because the US has unilaterally "
                "excluded South Africa'; CGII's Manish Chand said this could be the first G20 summit "
                "without a joint declaration, with only a chair's statement likely. (B, opinion)",
                ["statement likely. (B,"],
                id="47190-ev_41",
            ),
            pytest.param(
                "(B/C) Dec 8 2026 analyst comments: BCS Mir Investitsiy expects USD/RUB mostly 80-83 to "
                "end-December and calls exit from 80-85 highly unlikely; Finam's Potavin allows 84-85 by "
                "year end; Sinara base case sideways 82-83 in December, citing Middle East energy prices as"
                " key uncertainty.",
                ["highly unlikely; Finam's"],
                id="47195-ev_3 ev_4 ev_5",
            ),
            pytest.param(
                "CPC 6-10/8-14 day discussion issued 300 PM EST Thu Dec 10 2026 (A): past 30 days averaged "
                "above normal across nearly all CONUS; mild pattern likely to continue into latter half of "
                "December; largest above-normal temp probabilities (80-90%) for northern Great Plains and "
                "Upper Mississippi Valley; Southeast brief cold spell; progressive pattern limits precip "
                "confidence east of Rockies; large ensemble spread on possible Mid-Atlantic low around Dec "
                "18; increasingly wet pattern for West Coast and interior West Dec 16-20.",
                ["pattern likely to"],
                id="47197-ev_111 ev_112 ev_113",
            ),
        ],
    )
    def test_historical_claim(self, claim: str, quotes: list[str]):
        finding = Finding(claim=claim, source_url="https://weather.test", evidence_refs=["ev_1"])
        for index, quote in enumerate(["likely rain, unlikely snow, probable frost", *quotes]):
            finding.supports.append(
                FindingSupport(
                    source_url=finding.source_url,
                    quote=quote,
                    retrieved_how="plain",
                    content_origin="source_text",
                    evidence_ref=f"ev_{index + 1}",
                )
            )
            finding.evidence_refs = [support.evidence_ref for support in finding.supports]
            assert len(detachment_lint(finding)) == len(quotes) - index

    @pytest.mark.parametrize(
        "claim",
        [
            'The outlook says "very likely".',
            "The outlook says “very likely”.",
            "Monday Dec 21 'Rain showers likely...' (60% chance, outside the window)",
            "The outlook says \u2018very likely\u2019.",
        ],
    )
    def test_claim_only(self, claim):
        finding = Finding(claim=claim, quote="likely", derivation="likely", source_url="https://weather.test")
        assert not detachment_lint(finding)
        finding.topic = "likely"
        assert detachment_lint(finding)
        finding.topic = "weather"
        finding.visual_observation = claim
        assert detachment_lint(finding)


class TestMaterialize:
    @pytest.fixture
    def state(self):
        state = RigorState()
        for i, method in enumerate(["plain", "cache"], 1):
            ref = f"ev_{i}"
            state.delivered_evidence[ref] = DeliveredEvidence(
                ref=ref,
                source_url=f"https://example.test/{i}",
                text=str(i) * 1600,
                retrieval_method=method,
                content_origin="source_text",
                tool_call_id=str(i),
            )
        return state

    def validate(self, state, **kwargs):
        return validate_findings(
            [{"claim": "storage grew", "evidence_refs": ["ev_1"], **kwargs}],
            state,
            label="findings",
            delivered_image_ids=set(),
            image_sources={},
        )

    @pytest.mark.parametrize("key", ["quote", "retrieved_how", "verification_tier", "supports", "finding_id"])
    def test_code_owned(self, state, key):
        result = self.validate(state, **{key: "invented"})
        assert not result.accepted
        assert result.provenance_rejections == 1
        assert key in result.rejected[0]

    @pytest.mark.parametrize(
        "proposal",
        [{"evidence_refs": ["ev_99"]}, {"source_url": "https://example.test/2"}, {"evidence_kind": "run_python"}],
    )
    def test_bad_source(self, state, proposal):
        result = self.validate(state, **proposal)
        assert not result.accepted
        assert result.provenance_rejections == 1

    def test_mixed_computation_identifies_only_the_page_ref(self, state):
        computed = state.delivered_evidence["ev_2"].model_copy(
            update={"retrieval_method": "run_python", "input_sources": {"data": "https://example.test"}}
        )
        state.delivered_evidence["ev_2"] = computed
        result = self.validate(state, evidence_kind="run_python", evidence_refs=["ev_2", "ev_1"])
        assert not result.accepted
        assert "ev_1" in result.rejected[0]
        assert "ev_2" not in result.rejected[0]
        assert "input_files" not in result.rejected[0]
        assert self.validate(state, evidence_kind="run_python", evidence_refs=["ev_2"]).accepted

    def test_computed_source_may_be_any_declared_input(self, state):
        state.delivered_evidence["ev_2"] = state.delivered_evidence["ev_2"].model_copy(
            update={
                "retrieval_method": "run_python",
                "source_url": "https://example.test/a",
                "input_sources": {"a": "https://example.test/a", "b": "https://example.test/b"},
            }
        )
        computed = {"evidence_kind": "run_python", "evidence_refs": ["ev_2"]}
        assert self.validate(state, source_url="https://example.test/b", **computed).accepted
        assert not self.validate(state, source_url="https://example.test/c", **computed).accepted

    def test_computed_ref_without_declared_inputs(self, state):
        state.delivered_evidence["ev_1"] = state.delivered_evidence["ev_1"].model_copy(
            update={"retrieval_method": "run_python"}
        )
        result = self.validate(state, evidence_kind="run_python")
        assert not result.accepted
        assert "input_files" in result.rejected[0]

    @pytest.mark.parametrize("source_url", ["https://example.test/1?ref=other", ["https://example.test/1"]])
    def test_different_or_invalid_source_url_is_rejected(self, state, source_url):
        result = self.validate(state, source_url=source_url)
        assert not result.accepted
        assert result.provenance_rejections == 1

    @pytest.mark.parametrize(
        "source_url",
        [
            "HTTPS://EXAMPLE.TEST/1",
            "https://example.test/1/",
            "https://example.test/1#section",
            "HTTPS://EXAMPLE.TEST/1/#section",
        ],
    )
    def test_equivalent_source_url_is_accepted(self, state, source_url):
        result = self.validate(state, source_url=source_url)
        assert len(result.accepted) == 1
        assert not result.rejected

    def test_no_aggregate_cap(self, state):
        result = self.validate(state, evidence_refs=list(state.delivered_evidence))
        (finding,) = result.accepted
        assert finding.source_url == state.delivered_evidence["ev_1"].source_url
        assert [(s.quote, s.source_url, s.retrieved_how, s.evidence_ref) for s in finding.supports] == [
            (p.text, p.source_url, p.retrieval_method, p.ref) for p in state.delivered_evidence.values()
        ]
        bank_findings(state, result.accepted)
        assert state.findings[0].verification_tier == "fetched"
        rendered = render_findings(state.findings, [])
        for item in finding.supports:
            assert item.quote in rendered
            assert item.source_url in rendered

    def test_image_requires_delivered_source(self, state):
        raw = [
            {
                "claim": "peak",
                "evidence_kind": "image",
                "source_url": "https://chart.test",
                "image_id": "chart",
                "visual_observation": "peak at 42",
            }
        ]
        for ids, sources, accepted in [
            (set(), {"https://chart.test"}, False),
            ({"chart"}, {"https://wrong.test"}, False),
            ({"chart"}, {"https://chart.test"}, True),
        ]:
            result = validate_findings(
                raw, state, label="final_findings", delivered_image_ids=ids, image_sources={"chart": sources}
            )
            assert bool(result.accepted) == accepted
