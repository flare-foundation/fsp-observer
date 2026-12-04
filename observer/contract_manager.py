from collections.abc import Sequence

from attrs import define
from eth_typing import ChecksumAddress

from configuration.types import Contract, Contracts, Event
from observer import metrics
from observer.message import Message, MessageLevel


@define
class ContractManager:
    contracts: Contracts

    def get_contracts_list(self) -> list[Contract]:
        return [getattr(self.contracts, c.name) for c in self.contracts.__attrs_attrs__]

    def get_events(self) -> dict[str, Event]:
        contracts = self.get_contracts_list()
        return {
            e.signature: e for c in contracts for e in c.events_by_signature.values()
        }

    def check_submission_address(
        self, address: ChecksumAddress | None
    ) -> Sequence[Message]:
        mb = Message.builder()
        messages = []
        if address != self.contracts.Submission.address:
            metrics.CONTRACT_ADDRESS_WRONG.labels(
                identity_address=metrics.identity_address, contract="submission"
            ).inc()
            messages.append(
                mb.build(MessageLevel.CRITICAL, "Incorrect Submmission address")
            )
        return messages

    def check_relay_address(self, address: ChecksumAddress) -> Sequence[Message]:
        mb = Message.builder()
        messages = []
        if address != self.contracts.Relay.address:
            metrics.CONTRACT_ADDRESS_WRONG.labels(
                identity_address=metrics.identity_address, contract="relay"
            ).inc()
            messages.append(mb.build(MessageLevel.CRITICAL, "Incorrect Relay address"))
        return messages
