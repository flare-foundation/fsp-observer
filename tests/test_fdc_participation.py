"""FlareWatch regression test: FDC participation must not read 0 on good rounds.

From the 2026-11 Relay redeploy, voters sign the chain-bound digest
keccak256(chainId || message). The observer kept recovering the signer from
the legacy keccak256(message) digest, so every one of our FDC submitSignatures
looked like a signature mismatch, no round was ever marked as participated and
flare_fsp_fdc_participation_rate_bips sat at 0 while Flare paid 99.8 %.

Runs with the image's own interpreter, no extra dependency:
    python -m unittest discover -s tests -v
"""

import unittest
from collections import deque
from types import SimpleNamespace

from eth_account import Account
from eth_account.messages import _hash_eip191_message, encode_defunct
from eth_utils import keccak

from configuration.config import get_epoch
from observer import metrics
from observer.message import Message
from observer.types import ProtocolMessageRelayed
from observer.validation import fdc
from observer.validation.minimal_conditions import (
    MinimalConditions,
    fdc_participation_samples,
)
from observer.validation.signature import Signature
from observer.voting_round import VotingRound

FLARE = 14
# throwaway test key, never used on any network
KEY = "0x" + "11" * 32
SIGNER = Account.from_key(KEY).address
IDENTITY = "0x" + "aa" * 20


def _finalization(voting_round_id: int, ts: int) -> ProtocolMessageRelayed:
    return ProtocolMessageRelayed(
        protocol_id=200,
        voting_round_id=voting_round_id,
        is_secure_random=True,
        merkle_root="ab" * 32,
        timestamp=ts,
    )


def _sign(digest: bytes) -> SimpleNamespace:
    sig = Account.unsafe_sign_hash(digest, KEY)
    return SimpleNamespace(
        v=format(sig.v, "x"), r=format(sig.r, "064x"), s=format(sig.s, "064x")
    )


def _chain_bound_digest(f: ProtocolMessageRelayed, chain_id: int) -> bytes:
    message = (
        f.protocol_id.to_bytes(1, "big")
        + f.voting_round_id.to_bytes(4, "big")
        + f.is_secure_random.to_bytes(1, "big")
        + bytes.fromhex(f.merkle_root)
    )
    return _hash_eip191_message(
        encode_defunct(keccak(chain_id.to_bytes(32, "big") + message))
    )


def _good_round(voting_round_id: int, signer: str = SIGNER) -> tuple[VotingRound, list]:
    """A finished FDC round in which we signed the finalized root in time."""
    ve = get_epoch(FLARE).voting_epoch(voting_round_id)
    in_window = ve.next.start_s + 10
    fin = _finalization(voting_round_id, in_window)
    round = VotingRound(ve)
    round.fdc.consensus_bitvote[b"\x00\x01\x80"] += 1
    wpp = SimpleNamespace(
        wtx_data=SimpleNamespace(timestamp=in_window),
        parsed_payload=SimpleNamespace(
            payload=SimpleNamespace(signature=_sign(_chain_bound_digest(fin, FLARE)))
        ),
    )
    issues = fdc.check_submit_signatures(
        submit_2=None,
        submit_signatures=wpp,
        finalization=fin,
        extracted_round=SimpleNamespace(submit_signatures=SimpleNamespace(early=[])),
        message_builder=Message.builder(),
        entity=SimpleNamespace(
            identity_address=IDENTITY,
            signing_policy_address=signer,
            submit_signatures_address=IDENTITY,
        ),
        round=round,
        config=SimpleNamespace(chain_id=FLARE),
    )
    return round, list(issues)


class ChainBoundSignature(unittest.TestCase):
    def test_chain_bound_signature_is_ours(self):
        fin = _finalization(1_530_308, 0)
        s = Signature.from_parsed_signature(_sign(_chain_bound_digest(fin, FLARE)))
        self.assertTrue(s.signs_finalization(fin, FLARE, SIGNER))

    def test_legacy_only_recovery_is_what_broke(self):
        # the pre-fix check recovered from the legacy digest only: a valid
        # chain-bound signature then resolves to a random address
        fin = _finalization(1_530_308, 0)
        s = Signature.from_parsed_signature(_sign(_chain_bound_digest(fin, FLARE)))
        legacy, _ = fin.to_signed_hashes(FLARE)
        self.assertNotEqual(
            s.recover_public_key_from_msg_hash(legacy).to_checksum_address(), SIGNER
        )

    def test_other_chain_or_key_still_mismatches(self):
        fin = _finalization(1_530_308, 0)
        s = Signature.from_parsed_signature(_sign(_chain_bound_digest(fin, 19)))
        self.assertFalse(s.signs_finalization(fin, FLARE, SIGNER))
        self.assertFalse(
            Signature.from_parsed_signature(
                _sign(_chain_bound_digest(fin, FLARE))
            ).signs_finalization(fin, FLARE, IDENTITY)
        )


class FdcParticipationRate(unittest.TestCase):
    def setUp(self):
        metrics.setup(IDENTITY)

    def _rate(self) -> float:
        return metrics.FDC_PARTICIPATION_RATE.labels(
            identity_address=IDENTITY
        )._value.get()

    def test_good_round_counts_as_participated(self):
        round, issues = _good_round(1_530_308)
        self.assertEqual(issues, [])
        self.assertTrue(round.submitted_signatures)

    def test_real_mismatch_still_flags_and_does_not_count(self):
        round, issues = _good_round(1_530_308, signer=IDENTITY)
        self.assertEqual(len(issues), 1)
        self.assertIn("doesn't match finalization", issues[0].message)
        self.assertFalse(round.submitted_signatures)

    def test_rate_over_window_is_real_not_zero(self):
        # 80 rounds = the 2 h window; we miss 1 (no signatures), 1 round has
        # no FDC vote on chain at all and must be left out of the denominator
        rounds = [_good_round(1_530_300 + i)[0] for i in range(79)]
        missed = VotingRound(get_epoch(FLARE).voting_epoch(1_530_379))
        missed.fdc.consensus_bitvote[b"\x00\x01\x80"] += 1
        idle = VotingRound(get_epoch(FLARE).voting_epoch(1_530_380))
        window: deque[bool] = deque(maxlen=80)
        window.extend(fdc_participation_samples([*rounds, missed, idle]))

        self.assertEqual(len(window), 80)
        MinimalConditions().for_network(FLARE).calculate_fdc_participation(window)
        self.assertEqual(self._rate(), 79 * 10_000 // 80)  # 9875 bips


if __name__ == "__main__":
    unittest.main()
