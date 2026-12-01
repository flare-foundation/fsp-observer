from collections.abc import Sequence
from typing import TYPE_CHECKING

from py_flare_common.fsp.messaging import parse_generic_tx
from py_flare_common.fsp.messaging.byte_parser import ByteParser
from py_flare_common.fsp.messaging.types import (
    FtsoSubmit1,
    FtsoSubmit2,
    SubmitSignatures,
)
from py_flare_common.ftso.commit import commit_hash

from .. import metrics
from ..alert_text import (
    FTSO_COMMIT_REVEAL_MISMATCH,
    FTSO_NO_SUBMIT1,
    FTSO_NO_SUBMIT_SIGNATURES,
    FTSO_SIGNATURE_MISMATCH,
    FTSO_SUBMIT1_HASH_LENGTH,
    FTSO_SUBMIT1_LATE,
    FTSO_SUBMIT2_MISSING_OR_OUT_OF_WINDOW,
    GRACE_PERIOD_LATE_SIGNATURES,
    build_alert,
)
from ..message import Message, MessageBuilder, MessageLevel
from ..reward_epoch_manager import Entity
from ..types import ProtocolMessageRelayed
from ..voting_round import VotingRound, WParsedPayload
from .signature import Signature
from .types import ValidateFn

if TYPE_CHECKING:
    from configuration.types import Configuration
    from observer.validation.validation import ExtractedEntityVotingRound


# NOTE:(matej) stupid type cast
def _check_type(f: ValidateFn[FtsoSubmit1, FtsoSubmit2, SubmitSignatures]):
    return f


@_check_type
def check_submit_1(
    submit_1: WParsedPayload[FtsoSubmit1] | None,
    message_builder: MessageBuilder,
    entity: Entity,
    round: VotingRound,
    extracted_round: ExtractedEntityVotingRound[
        FtsoSubmit1, FtsoSubmit2, SubmitSignatures
    ],
    **_,
) -> Sequence[Message]:
    issues = []
    mb = message_builder

    # NOTE:(matej) In ftso protocol submit1 is used for sending the commit hash
    # this means that the messsage must exist and its payload should be 32 bytes.
    # we perform the following checks:
    # - submit1 doesn't exist -> error
    # - submit1 exists but commit hash length isn't 32 -> error
    # - submit1 exists but was sent before or after submission window -> warning

    if late := extracted_round.submit_1.late:
        tx_hashes = ", ".join([tx.wtx_data.hash.to_0x_hex() for tx in late])
        # TODO: (@miha.gyergyek.aflabs) Eventually configurable
        # level = MessageLevel.WARNING
        level = MessageLevel.ERROR
        issues.append(
            mb.build(
                level,
                build_alert(
                    summary="submit1 transactions sent after correct time interval",
                    diagnosis=FTSO_SUBMIT1_LATE["diagnosis"],
                    evidence={
                        "identity": entity.identity_address,
                        "submit_addr": entity.submit_address,
                        "voting_epoch": round.voting_epoch.id,
                        "start_unix": round.voting_epoch.start_s,
                        "late_tx_hashes": tx_hashes,
                    },
                    actions=FTSO_SUBMIT1_LATE["actions"],
                ),
            )
        )

    if submit_1 is None and not late:
        issues.append(
            mb.build(
                MessageLevel.ERROR,
                build_alert(
                    summary="no submit1 transaction",
                    diagnosis=FTSO_NO_SUBMIT1["diagnosis"],
                    evidence={
                        "identity": entity.identity_address,
                        "submit_addr": entity.submit_address,
                        "voting_epoch": round.voting_epoch.id,
                        "start_unix": round.voting_epoch.start_s,
                    },
                    actions=FTSO_NO_SUBMIT1["actions"],
                ),
            )
        )

    if submit_1 is not None:
        hash_len = len(submit_1.parsed_payload.payload.commit_hash)
        if hash_len != 32:
            issues.append(
                mb.build(
                    MessageLevel.ERROR,
                    build_alert(
                        summary=(
                            f"submit1 commit hash unexpected length "
                            f"({hash_len}), expected 32"
                        ),
                        diagnosis=FTSO_SUBMIT1_HASH_LENGTH["diagnosis"],
                        evidence={
                            "identity": entity.identity_address,
                            "submit_addr": entity.submit_address,
                            "voting_epoch": round.voting_epoch.id,
                            "actual_length": hash_len,
                            "expected_length": 32,
                            "tx_hash": (
                                submit_1.wtx_data.hash.to_0x_hex()
                                if hasattr(submit_1, "wtx_data")
                                else "(unavailable)"
                            ),
                        },
                        actions=FTSO_SUBMIT1_HASH_LENGTH["actions"],
                    ),
                )
            )

    return issues


@_check_type
def check_submit_2(
    submit_1: WParsedPayload[FtsoSubmit1] | None,
    submit_2: WParsedPayload[FtsoSubmit2] | None,
    message_builder: MessageBuilder,
    entity: Entity,
    round: VotingRound,
    config: Configuration,
    extracted_round: ExtractedEntityVotingRound[
        FtsoSubmit1, FtsoSubmit2, SubmitSignatures
    ],
    **_,
) -> Sequence[Message]:
    issues = []
    mb = message_builder

    # NOTE:(matej) In ftso protocol submit2 is used for sending the reveal
    # this means that the messsage must exist and its hash must match submit1.
    # Additionally decoded ftso values must have values that aren't null and
    # are in range of minimal conditions
    # we perform the following checks:
    # - submit1 doesn't exist and submit2 doesn't exist in the right interval -> error
    # - submit1 exists and submit2 doesn't in the right interval -> reveal offence
    # - both exist but reveal hash doesn't match commit hash -> reveal offence
    # - ftso values have null values -> warning
    # - ftso value have values that aren't in range of minimal conditions -> warning
    # - ftso values have incorrect length -> warning

    early = extracted_round.submit_2.early
    late = extracted_round.submit_2.late
    # TODO: (miha.gyergyek.aflabs) this should be configurable
    level = MessageLevel.ERROR
    message: str = ""
    if early and late:
        early_tx_hashes = ", ".join([tx.wtx_data.hash.to_0x_hex() for tx in early])
        late_tx_hashes = ", ".join([tx.wtx_data.hash.to_0x_hex() for tx in late])
        message = (
            "submit2 transactions sent outside correct time interval. "
            f"Before: {early_tx_hashes}, "
            f"after: {late_tx_hashes}"
        )
    elif early and not late:
        early_tx_hashes = ", ".join([tx.wtx_data.hash.to_0x_hex() for tx in early])
        message = (
            f"submit2 transactions sent before correct time interval: {early_tx_hashes}"
        )
    elif late and not early:
        late_tx_hashes = ", ".join([tx.wtx_data.hash.to_0x_hex() for tx in late])
        message = (
            f"submit2 transactions sent after correct time interval: {late_tx_hashes}"
        )
    elif not early and not late:
        message = "no submit2 transaction"

    if submit_2 is None:
        reveal_offence = submit_1 is not None
        if reveal_offence:
            metrics.REVEAL_OFFENCE.labels(
                identity_address=metrics.identity_address, protocol="ftso"
            ).inc()
            level = MessageLevel.CRITICAL
        issues.append(
            mb.build(
                level,
                build_alert(
                    summary=(
                        message + (". REVEAL OFFENCE." if reveal_offence else "")
                    ),
                    diagnosis=FTSO_SUBMIT2_MISSING_OR_OUT_OF_WINDOW["diagnosis"],
                    evidence={
                        "identity": entity.identity_address,
                        "submit_addr": entity.submit_address,
                        "voting_epoch": round.voting_epoch.id,
                        "start_unix": round.voting_epoch.start_s,
                        "submit1_present": submit_1 is not None,
                        "reveal_offence": reveal_offence,
                    },
                    actions=FTSO_SUBMIT2_MISSING_OR_OUT_OF_WINDOW["actions"],
                ),
            )
        )

    if submit_1 is not None and submit_2 is not None:
        # TODO:(matej) should just build back from parsed message
        bp = ByteParser(parse_generic_tx(submit_2.wtx_data.input).ftso.payload)
        rnd = bp.uint256()
        feed_v = bp.drain()

        hashed = commit_hash(entity.submit_address, round.voting_epoch.id, rnd, feed_v)

        if submit_1.parsed_payload.payload.commit_hash.hex() != hashed:
            metrics.REVEAL_OFFENCE.labels(
                identity_address=metrics.identity_address, protocol="ftso"
            ).inc()
            issues.append(
                mb.build(
                    MessageLevel.CRITICAL,
                    build_alert(
                        summary=(
                            "commit hash and reveal didn't match, "
                            "causing reveal offence"
                        ),
                        diagnosis=FTSO_COMMIT_REVEAL_MISMATCH["diagnosis"],
                        evidence={
                            "identity": entity.identity_address,
                            "submit_addr": entity.submit_address,
                            "voting_epoch": round.voting_epoch.id,
                            "commit_hash_in_submit1": (
                                submit_1.parsed_payload.payload.commit_hash.hex()
                            ),
                            "computed_from_reveal": hashed,
                        },
                        actions=FTSO_COMMIT_REVEAL_MISMATCH["actions"],
                    ),
                ),
            )

    if submit_2 is not None:
        medians = round.ftso.medians
        values = submit_2.parsed_payload.payload.values

        # a submission may omit trailing feeds; interpret those missing feeds as None so
        # they are validated like explicitly-missing values instead of tripping the
        # length check below
        if len(values) < len(medians):
            values = list(values) + [None] * (len(medians) - len(values))

        if len(values) != len(medians):
            issues.append(
                mb.build(
                    MessageLevel.WARNING,
                    (
                        f"submit2 had values for {len(values)} feeds, "
                        f"expected {len(medians)}"
                    ),
                )
            )

        else:
            none_indices = []
            minimal_condition_indices = []

            for i, (v, m) in enumerate(zip(values, medians, strict=False)):
                if v is None:
                    none_indices.append(str(i))
                    continue

                # no consensus median for this feed, nothing to compare against
                if m is None:
                    continue

                # as per https://proposals.flare.network/FIP/FIP_10.html
                mcb_low = m.value * 0.995
                mcb_high = m.value * 1.005

                if not (mcb_low <= v <= mcb_high):
                    minimal_condition_indices.append(str(i))

            if none_indices and not config.suppress_ftso_missing_feed:
                ind = ", ".join(none_indices)
                issues.append(
                    mb.build(
                        MessageLevel.WARNING,
                        f"submit2 had 'None' on indices {ind}",
                    )
                )

            # TODO:(matej) change this to a sampling array instead
            # if minimal_condition_indices:
            #     ind = ", ".join(minimal_condition_indices)
            #     issues.append(
            #         mb.build(
            #             MessageLevel.WARNING,
            #             f"submit2 values missed minimal conditions on indices {ind}",
            #         )
            #     )

        if early or late:
            issues.append(mb.build(level, message))

    return issues


@_check_type
def check_submit_signatures(
    submit_signatures: WParsedPayload[SubmitSignatures] | None,
    finalization: ProtocolMessageRelayed | None,
    message_builder: MessageBuilder,
    entity: Entity,
    round: VotingRound,
    extracted_round: ExtractedEntityVotingRound[
        FtsoSubmit1, FtsoSubmit2, SubmitSignatures
    ],
    config: Configuration,
    **_,
) -> Sequence[Message]:
    issues = []
    mb = message_builder

    # NOTE:(matej) In ftso protocol submitSignatures is used for sending the signature
    # of finalization struct (ProtocolMessageRelayed event on chain). This means that
    # the message must exist and the signature must match the finalization. Additionally
    # the signature must be deposited before the end of grace period or finalization on
    # chain (whichever is later)
    # we perform the following checks:
    # - submitSignatures doesn't exist in the correct interval -> error
    # - submitSignature was sent after the deadline -> warning
    # - signature doesn't match finalization -> error

    early = extracted_round.submit_signatures.early
    # TODO: (miha.gyergyek.aflabs) this should be configurable
    level = MessageLevel.ERROR
    message: str = ""
    if early := extracted_round.submit_signatures.early:
        tx_hashes = ", ".join([tx.wtx_data.hash.to_0x_hex() for tx in early])
        message = (
            "submit signatures transactions sent before correct time "
            f"interval: {tx_hashes}"
        )

    if submit_signatures is None:
        if not early:
            issues.append(
                mb.build(
                    MessageLevel.ERROR,
                    build_alert(
                        summary="no submitSignatures transaction",
                        diagnosis=FTSO_NO_SUBMIT_SIGNATURES["diagnosis"],
                        evidence={
                            "identity": entity.identity_address,
                            "submit_sigs_to": entity.submit_signatures_address,
                            "signing_policy": entity.signing_policy_address,
                            "voting_epoch": round.voting_epoch.id,
                            "start_unix": round.voting_epoch.start_s,
                        },
                        actions=FTSO_NO_SUBMIT_SIGNATURES["actions"],
                    ),
                ),
            )
        else:
            issues.append(mb.build(level, message))

    if submit_signatures is not None:
        deadline = max(
            round.voting_epoch.next.start_s + 60,
            (finalization and finalization.timestamp) or 0,
        )

        if submit_signatures.wtx_data.timestamp > deadline:
            metrics.SIGNATURE_GRACE_PERIOD_MISSED.labels(
                identity_address=metrics.identity_address, protocol="ftso"
            ).inc()
            issues.append(
                mb.build(
                    MessageLevel.WARNING,
                    build_alert(
                        summary=(
                            "submitSignatures sent after grace period, "
                            "causing loss of rewards"
                        ),
                        diagnosis=GRACE_PERIOD_LATE_SIGNATURES["diagnosis"],
                        evidence={
                            "identity": entity.identity_address,
                            "submit_sigs_to": entity.submit_signatures_address,
                            "voting_epoch": round.voting_epoch.id,
                            "deadline_unix": deadline,
                            "actual_tx_ts": submit_signatures.wtx_data.timestamp,
                            "late_by_seconds": (
                                submit_signatures.wtx_data.timestamp - deadline
                            ),
                        },
                        actions=GRACE_PERIOD_LATE_SIGNATURES["actions"],
                    ),
                )
            )

        if early:
            issues.append(mb.build(level, message))

    if submit_signatures is not None and finalization is not None:
        s = Signature.from_parsed_signature(
            submit_signatures.parsed_payload.payload.signature
        )
        if not s.signs_finalization(
            finalization, config.chain_id, entity.signing_policy_address
        ):
            metrics.SIGNATURE_MISMATCH.labels(
                identity_address=metrics.identity_address, protocol="ftso"
            ).inc()
            issues.append(
                mb.build(
                    MessageLevel.ERROR,
                    build_alert(
                        summary="submitSignatures signature doesn't match finalization",
                        diagnosis=FTSO_SIGNATURE_MISMATCH["diagnosis"],
                        evidence={
                            "identity": entity.identity_address,
                            "expected_signer": entity.signing_policy_address,
                            "recovered_signer": s.chain_bound_signer(
                                finalization, config.chain_id
                            ),
                            "voting_epoch": round.voting_epoch.id,
                            "start_unix": round.voting_epoch.start_s,
                        },
                        actions=FTSO_SIGNATURE_MISMATCH["actions"],
                    ),
                ),
            )

    return issues
