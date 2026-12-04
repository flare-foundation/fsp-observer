"""FlareWatch regression test: a fast update relayed by someone else's contract
must not crash the observer.

From 2026-12-01 the Flare observer restarted ~40 times with "Could not find any
function with matching selector": for every FastUpdateFeedsSubmitted event, from
any entity, it decoded the tx as Submission.submitAndPass, but third parties now
push providers' signed updates from their own contracts. The fixtures are the
real Flare txs seen at our crashes (via tx.to, selector):
  0xb9e3648d...5139 block 76077910 (crash 12-04 17:30:27Z) bot 0x8af94452, 0x00000005
  0xc66a78ba...7621 block 75959092 (crash 12-03 04:45:18Z) Multicall3, aggregate3
  0x558d6fc5...00b3 block 76085848 (crash 12-04 20:03:34Z) 0x0f8303c2, 0x00000000

Runs with the image's own interpreter, no extra dependency:
    python -m unittest discover -s tests -t . -v
"""

import json
import pathlib
import unittest
from types import SimpleNamespace
from typing import cast

from hexbytes import HexBytes
from web3 import AsyncWeb3, Web3
from web3.types import TxData

from configuration.types import Configuration, Contract
from observer import metrics
from observer.observer import calculate_update_from_tx
from tests import test_fast_update_tx as upstream

FIXTURES = json.loads(
    (pathlib.Path(__file__).parent / "fixtures" / "relayed_fast_updates_flare.json")
    .read_text()
)
SUBMISSION = upstream.SUBMISSION


def _tx(d: dict) -> TxData:
    return cast(
        TxData,
        {
            "hash": HexBytes(d["hash"]),
            "from": Web3.to_checksum_address(d["from"]),
            "to": Web3.to_checksum_address(d["to"]),
            "input": HexBytes(d["input"]),
        },
    )


class RelayedFastUpdate(unittest.TestCase):
    def test_real_crash_txs_are_what_crashed_the_old_code(self) -> None:
        sub = Web3().eth.contract(
            abi=upstream._config().contracts.Submission.abi, address=SUBMISSION
        )
        for h, d in FIXTURES.items():
            with self.subTest(tx=h), self.assertRaisesRegex(
                ValueError, "matching selector"
            ):
                sub.decode_function_input(d["input"])

    def test_real_crash_txs_are_skipped(self) -> None:
        for h, d in FIXTURES.items():
            with self.subTest(tx=h):
                self.assertIsNone(
                    calculate_update_from_tx(upstream._config(), AsyncWeb3(), _tx(d))
                )

    def test_undecodable_submit_and_pass_is_skipped_not_raised(self) -> None:
        # right contract and selector but a body the ABI can't decode (a future
        # contract change): log and skip, never crash
        bad = upstream.SUBMIT_AND_PASS_INPUT[:10] + "00" * 8
        tx = upstream._tx(SUBMISSION, bad)
        self.assertIsNone(calculate_update_from_tx(upstream._config(), AsyncWeb3(), tx))

    def test_direct_submit_and_pass_still_decodes(self) -> None:
        upstream.test_submit_and_pass_decodes_to_the_event_signer()

    def test_upstream_cases(self) -> None:
        upstream.test_update_relayed_by_another_contract_is_not_decoded()
        upstream.test_submission_call_other_than_submit_and_pass_is_not_decoded()


class NoZeroAfterRestart(unittest.TestCase):
    def test_uptime_and_fdc_have_no_sample_before_the_first_real_one(self) -> None:
        ia = "0x" + "ab" * 20  # an identity no other test sets a gauge for
        metrics.setup(ia)
        metrics.initialize_labels(node_ids=["NodeID-test"])
        names = {
            s.name
            for fam in metrics.NODE_UPTIME_RATIO.collect()
            + metrics.FDC_PARTICIPATION_RATE.collect()
            for s in fam.samples
            if s.labels.get("identity_address") == ia
        }
        self.assertEqual(names, set(), "a restart must read 'no data', not 0")
        started = [
            s.value
            for fam in metrics.OBSERVER_STARTED.collect()
            for s in fam.samples
            if s.labels.get("identity_address") == ia
        ]
        self.assertEqual(len(started), 1)
        self.assertGreater(started[0], 1.7e9)


class CrashExitsNonZero(unittest.TestCase):
    def test_main_exits_1_on_a_fatal_error(self) -> None:
        import main as entry

        async def boom(_config: object) -> None:
            raise ValueError("Could not find any function with matching selector")

        orig_loop, orig_log = entry.observer_loop, entry.log_message
        entry.observer_loop, entry.log_message = boom, lambda *a, **k: None
        try:
            with self.assertLogs(level="ERROR"), self.assertRaises(SystemExit) as cm:
                entry.main(cast(Configuration, SimpleNamespace(chain_id=14)))
        finally:
            entry.observer_loop, entry.log_message = orig_loop, orig_log
        self.assertEqual(cm.exception.code, 1)


if __name__ == "__main__":
    unittest.main()
