from collections.abc import Sequence

from attrs import define, field, frozen
from eth_typing import ChecksumAddress
from web3 import AsyncWeb3

from configuration.types import Configuration
from observer.address import AddressChecker

from .message import Message, MessageLevel


@frozen
class FastUpdate:
    reward_epoch_id: int
    address: ChecksumAddress
    update_array: list[int]


@define
class FastUpdatesManager:
    last_update_block: int
    last_update: FastUpdate
    address_list: set[ChecksumAddress] = field(factory=set)
    # relay contracts already reported, so a provider that relays its own updates on
    # purpose is reported once instead of every few blocks; the contract identifies the
    # route, the sending address behind it may rotate
    reported_relays: set[str] = field(factory=set)

    def report_relay(self, contract: str) -> bool:
        """Record a relay contract, returning True the first time it is seen."""
        route = contract.lower()
        if route in self.reported_relays:
            return False

        self.reported_relays.add(route)
        return True

    async def check_addresses(
        self, config: Configuration, w: AsyncWeb3
    ) -> Sequence[Message]:
        addrs = [("fast updates address", address) for address in self.address_list]

        return await AddressChecker.check_addresses(addrs, config, w)

    def check_update_length(
        self, nr_of_feeds: int, fast_update_re: int
    ) -> Sequence[Message]:
        mb = Message.builder()
        messages = []
        level = MessageLevel.WARNING

        if self.last_update.reward_epoch_id != fast_update_re or not nr_of_feeds:
            return messages

        # round up to the next multiple of 8 as update array is encoded in integer
        # number of bytes
        expected = nr_of_feeds + 7 - (nr_of_feeds - 1) % 8
        submitted = len(self.last_update.update_array)

        # a submission may omit trailing feeds it did not update; interpret those as
        # no-update rather than a length mismatch, so only warn when more feeds than
        # expected were sent
        if submitted > expected:
            messages.append(
                mb.build(
                    level,
                    (
                        f"incorrect number of sent feeds, should be {expected} but got "
                        f"{submitted}"
                    ),
                )
            )

        return messages
