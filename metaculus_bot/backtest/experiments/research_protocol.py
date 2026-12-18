"""The two protocols use the same live research harness."""

from metaculus_bot.backtest.experiment import LiveExperiment
from metaculus_bot.backtest.live.report import write_live_report
from metaculus_bot.backtest.live.rigor.prompt import build_rigor_system_prompt
from metaculus_bot.backtest.live.rigor.protocol import RigorProtocol
from metaculus_bot.research.agentic.protocol import ResearchProtocol, SimpleProtocol
from metaculus_bot.research.agentic_gap_fill import LoopInputs

SIMPLE_ARM, RIGOR_ARM = "simple", "rigor"
PRE_SUFFIX = "_pre"
BRIEFING_ARM = "briefing"
RESEARCH_PROTOCOL = LiveExperiment("research_protocol", (SIMPLE_ARM, RIGOR_ARM), "haiku", write_live_report)


def protocol_for(arm: str) -> ResearchProtocol:
    if arm == SIMPLE_ARM:
        return SimpleProtocol()
    if arm == RIGOR_ARM:
        return RigorProtocol()
    raise ValueError(arm)


def system_prompt_for(arm: str, inputs: LoopInputs, today: str) -> str:
    if arm == SIMPLE_ARM:
        return inputs.system_prompt
    if arm == RIGOR_ARM:
        return build_rigor_system_prompt(today)
    raise ValueError(arm)
