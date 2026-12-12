"""Broad recovery must be deliberate even when a handler logs the traceback."""

import pytest

from scripts.check_exception_handlers import violations


@pytest.mark.parametrize("caught", ["Exception", "BaseException", "(ValueError, Exception)", "builtins.Exception"])
def test_logging_does_not_excuse_swallowing(caught: str) -> None:
    source = f"try:\n    run()\nexcept {caught}:  # noqa: BLE001\n    logger.exception('failure')\n"
    assert list(violations(source)) == [3]
    assert not list(violations(source + "    raise\n"))


def test_conditional_reraise_can_swallow() -> None:
    source = "try:\n    run()\nexcept Exception:\n    if fatal:\n        raise\n"
    assert list(violations(source)) == [3]


def test_expected_exception_can_recover() -> None:
    assert not list(violations("try:\n    run()\nexcept TimeoutError:\n    recover()\n"))


def test_multiline_fallback_requires_a_reason() -> None:
    source = "try:\n    run()\nexcept (\n    Exception\n):  # HARNESS-SCAN-EXEMPT-broad-except{}\n    recover()\n"
    assert list(violations(source.format(""))) == [3]
    assert not list(violations(source.format(": forecasting must survive a research failure")))


def test_early_return_can_bypass_a_final_raise() -> None:
    source = "try:\n    run()\nexcept Exception:\n    if retry:\n        return\n    raise\n"
    assert list(violations(source)) == [3]
