import logging
from typing import cast

import pytest
from web3.types import TxData

from observer.fast_updates_manager import FastUpdate, FastUpdatesManager
from observer.observer import log_relayed_update

SENDER = "0x51096Dff28345be0EA8F6b6395cFBE1FCa5daD17"
RELAY_CONTRACT = "0x8af94452F6f47F3A16d901bC902a51FF4855f46E"


def _manager() -> FastUpdatesManager:
    return FastUpdatesManager(0, FastUpdate(0, SENDER, []))  # type: ignore[arg-type]


def test_a_relay_contract_is_reported_once() -> None:
    fum = _manager()

    assert fum.report_relay(RELAY_CONTRACT)
    assert not fum.report_relay(RELAY_CONTRACT)
    # the rpc may hand back either casing of the same address
    assert not fum.report_relay(RELAY_CONTRACT.lower())


def test_another_relay_contract_is_reported_again() -> None:
    fum = _manager()
    fum.report_relay(RELAY_CONTRACT)

    assert fum.report_relay("0x" + "22" * 20)


def test_a_relayed_update_is_warned_about_once_then_logged_at_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fum = _manager()
    tx = cast(TxData, {"from": SENDER, "to": RELAY_CONTRACT})

    with caplog.at_level(logging.DEBUG, logger="observer.observer"):
        log_relayed_update(fum, tx, 75798933)
        log_relayed_update(fum, tx, 75798940)

    assert [r.levelno for r in caplog.records] == [logging.WARNING, logging.DEBUG]
    assert "#75798933" in caplog.records[0].message
    assert RELAY_CONTRACT in caplog.records[0].message
    assert SENDER in caplog.records[0].message
    assert "#75798940" in caplog.records[1].message
