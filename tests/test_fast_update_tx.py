from types import SimpleNamespace
from typing import cast

from web3 import AsyncWeb3, Web3
from web3.types import TxData

from configuration.types import Configuration, Contract
from observer.observer import calculate_update_from_tx

SUBMISSION = Web3.to_checksum_address("0x2cA6571Daa15ce734Bbd0Bf27D5C9D16787fc33f")
FAST_UPDATER = Web3.to_checksum_address("0xdBF71d7840934EB82FA10173103D4e9fd4054dd1")

# flare tx 0xacf529ee…2965 (block 75798925): a provider's own Submission.submitAndPass;
# its FastUpdateFeedsSubmitted event names signing policy 0xd49fc3cd…80e0
SUBMIT_AND_PASS_INPUT = (
    "0x833bf6c0"
    "0000000000000000000000000000000000000000000000000000000000000020"
    "00000000000000000000000000000000000000000000000000000000000001a0"
    "0000000000000000000000000000000000000000000000000000000000000020"
    "000000000000000000000000000000000000000000000000000000000484998b"
    "000000000000000000000000000000000000000000000000000000000000002f"
    "0001ce33c88ac2bc4a1ceeb78feef5b5ed9865186c3e2866758dbe6e6668d996"
    "0ca648876c88695d10aeda851aa9d900b517f83cacfe7d931a2f7b01824411dd"
    "08a2922a94362150cb43af91a587bb774a64513285b4d53afb841b340bd99132"
    "0877ea3d9b0e309fb25f43e3a1937bf0aad8bcc86ba0080d54cf70bd14afedb6"
    "0000000000000000000000000000000000000000000000000000000000000140"
    "000000000000000000000000000000000000000000000000000000000000001c"
    "f5e2c0967b4a4182e77d4d995fb54282ef7091638937e14f5a1c00a87138170e"
    "710a6858adc651c52e7bd68bdd8098531a6a56b5b5a5ceb9f0cf0daa062af25b"
    "0000000000000000000000000000000000000000000000000000000000000010"
    "cfffffff17fff7dfffffddfc503f4fc500000000000000000000000000000000"
)
SENDER = "0x4dB00AB236c0813152BA97c5DB94Cd2E5ee3D03d"


def _config() -> Configuration:
    stub = SimpleNamespace(
        contracts=SimpleNamespace(
            Submission=Contract(
                "Submission", SUBMISSION, "configuration/artifacts/Submission.json"
            ),
            FastUpdater=Contract(
                "FastUpdater",
                FAST_UPDATER,
                "configuration/artifacts/FastUpdater.json",
            ),
        )
    )
    return cast(Configuration, stub)


def _tx(to: str, data: str) -> TxData:
    return cast(TxData, {"from": SENDER, "to": to, "input": data})


def test_submit_and_pass_decodes_to_the_event_signer() -> None:
    update = calculate_update_from_tx(
        _config(), AsyncWeb3(), _tx(SUBMISSION, SUBMIT_AND_PASS_INPUT)
    )

    assert update is not None
    spa, address, deltas = update
    assert spa.lower() == "d49fc3cdeeb888734734c485c4d1ca26372980e0"
    assert address == SENDER
    assert len(deltas) == 64


def test_update_relayed_by_another_contract_is_not_decoded() -> None:
    # flare tx 0x04fa385e…0377 (2026-12-01 03:14:59): a bot contract pushed three
    # providers' signed fast updates inside its own call, selector 0x00000005; this
    # crashed the observer with "Could not find any function with matching selector"
    bot_call = "0x00000005" + "00" * 64

    update = calculate_update_from_tx(
        _config(),
        AsyncWeb3(),
        _tx("0x8af94452F6f47F3A16d901bC902a51FF4855f46E", bot_call),
    )

    assert update is None


def test_submission_call_other_than_submit_and_pass_is_not_decoded() -> None:
    submit1 = "0x6c532fae" + "00" * 64

    update = calculate_update_from_tx(_config(), AsyncWeb3(), _tx(SUBMISSION, submit1))

    assert update is None


def test_submission_address_is_matched_case_insensitively() -> None:
    update = calculate_update_from_tx(
        _config(),
        AsyncWeb3(),
        _tx(SUBMISSION.lower(), SUBMIT_AND_PASS_INPUT),
    )

    assert update is not None
