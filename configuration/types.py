import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Self

from attrs import field, frozen
from eth_typing import ABI, ABIComponent, ABIEvent, ABIFunction, ChecksumAddress
from eth_utils.address import to_checksum_address
from py_flare_common.fsp.epoch.epoch import RewardEpoch, VotingEpoch
from py_flare_common.fsp.epoch.factory import RewardEpochFactory, VotingEpochFactory
from web3 import Web3


def un_prefix_0x(to_unprefixed: str) -> str:
    return to_unprefixed.removeprefix("0x")


def abi_from_file_location(file_location: str | list[str]) -> ABI:
    # a contract may be deployed with different abis across networks (e.g. an event
    # gains a field on testnet before mainnet), so we accept multiple artifact files
    # and merge their abis to recognize every deployed variant
    if isinstance(file_location, str):
        file_location = [file_location]

    abi = []
    for loc in file_location:
        with open(loc) as f:
            abi.extend(json.load(f)["abi"])
    return abi


def event_signature(event_abi: ABIEvent) -> str:
    assert "inputs" in event_abi
    params = ""
    for index, input in enumerate(event_abi["inputs"]):
        if index > 0:
            params += ","

        if input["type"] == "tuple[]":
            params += "("
            assert "components" in input
            for index2, tuple_component in enumerate(input["components"]):
                if index2 > 0:
                    params += ","

                params += tuple_component["type"]

            params += ")[]"

        elif input["type"] == "tuple":
            params += "("
            assert "components" in input
            for index2, tuple_component in enumerate(input["components"]):
                if index2 > 0:
                    params += ","

                params += tuple_component["type"]

            params += ")"

        else:
            params += input["type"]

    return un_prefix_0x(Web3.keccak(text=event_abi["name"] + "(" + params + ")").hex())  # type: ignore


def function_signature(function_name: str) -> str:
    return Web3.keccak(text=function_name).hex()[:8]


def canonicalize_base_type(base: str) -> str:
    if base == "uint":
        return "uint256"
    if base == "int":
        return "int256"
    return base


def full_type_from_param(param: ABIComponent) -> str:
    t = param["type"]
    m = re.match(r"([^\[]+)(.*)$", t)
    # parameter types will match this regex
    assert m
    base = m.group(1)
    suffix = m.group(2) or ""

    if base == "tuple":
        comps = param.get("components", [])
        inner = ",".join(full_type_from_param(c) for c in comps)
        return f"({inner}){suffix}"
    else:
        base_canon = canonicalize_base_type(base)
        return f"{base_canon}{suffix}"


@frozen
class Event:
    name: str
    abi: ABIEvent
    contract: Contract
    signature: str = field(init=False)

    def __str__(self) -> str:
        return f"Event: {self.name}, signature: {self.signature}"

    def __repr__(self) -> str:
        return f"Event: {self.name}, signature: {self.signature}"

    def __attrs_post_init__(self) -> None:
        object.__setattr__(self, "signature", event_signature(self.abi))


@frozen
class Function:
    name: str
    abi: ABIFunction
    contract: Contract
    signature: str = field(init=False)

    def to_full_name(self) -> str:
        assert "inputs" in self.abi
        inputs = self.abi["inputs"]
        types = ",".join(full_type_from_param(inp) for inp in inputs)
        return f"{self.name}({types})"

    def __str__(self) -> str:
        return f"Function: {self.to_full_name()}, signature: {self.signature}"

    def __repr__(self) -> str:
        return f"Function: {self.to_full_name()}, signature: {self.signature}"

    def __attrs_post_init__(self) -> None:
        object.__setattr__(self, "signature", function_signature(self.to_full_name()))


@frozen
class Contract:
    name: str
    address: ChecksumAddress
    abi: ABI = field(converter=abi_from_file_location)
    events: dict[str, Event] = field(init=False)
    # all events across merged abis, keyed by signature; unlike `events` this keeps
    # every variant of a same-named event (e.g. old and new VoterRegistered)
    events_by_signature: dict[str, Event] = field(init=False)
    functions: dict[str, Function] = field(init=False)

    def __str__(self) -> str:
        target_str = (
            f"Contract: {self.name}, addr.: {self.address}, "
            f"events: {self.events}, functions: {self.functions}"
        )
        return target_str

    def __repr__(self) -> str:
        target_str = (
            f"Contract: {self.name}, addr.: {self.address}, "
            f"events: {self.events}, functions: {self.functions}"
        )
        return target_str

    def __attrs_post_init__(self) -> None:
        events = {}
        events_by_signature = {}
        functions = {}
        for entry in self.abi:
            assert "type" in entry
            if entry["type"] == "event":
                assert "name" in entry
                event = Event(entry["name"], entry, self)
                events[entry["name"]] = event
                events_by_signature[event.signature] = event
            elif entry["type"] == "function":
                assert "name" in entry
                functions[entry["name"]] = Function(entry["name"], entry, self)
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "events_by_signature", events_by_signature)
        object.__setattr__(self, "functions", functions)


# NOTE:(matej) FlareContractRegistry smart contract always provides an up to date
# mapper ({name:address}) for all official Flare contracts. It is deployed on all 4
# chains on the SAME address and is guaranteed to never be redeployed. This is why we
# can hardcode it here
FLARE_CONTRACT_REGISTRY_ADDRESS = to_checksum_address(
    "0xaD67FE66660Fb8dFE9d6b1b4240d8650e30F6019"
)
FLARE_CONTRACT_REGISTRY_ABI = json.loads(
    Path("configuration/artifacts/FlareContractRegistry.json").read_text()
)


@frozen
class Contracts:
    VoterRegistry: Contract
    VoterPreRegistry: Contract
    FlareSystemsCalculator: Contract
    FlareSystemsManager: Contract
    Relay: Contract
    Submission: Contract
    FdcHub: Contract
    FastUpdater: Contract
    RewardManager: Contract
    ValidatorRewardManager: Contract

    # contracts upgraded on testnets ahead of mainnets, changing some event abis; we
    # load both the base and the "V2" artifact so every deployed variant is recognized
    _extra_artifacts: ClassVar[dict[str, list[str]]] = {
        "VoterRegistry": ["VoterRegistryV2"],
        "VoterPreRegistry": ["VoterPreRegistryV2"],
        "FlareSystemsCalculator": ["FlareSystemsCalculatorV2"],
    }

    @classmethod
    def get_contracts(cls, w: Web3) -> Self:
        attr_names = [a.name for a in cls.__attrs_attrs__]  # type: ignore

        registry = w.eth.contract(
            address=FLARE_CONTRACT_REGISTRY_ADDRESS,
            abi=FLARE_CONTRACT_REGISTRY_ABI,
        )

        kwargs = {}
        for name in attr_names:
            address = to_checksum_address(
                registry.functions.getContractAddressByName(name).call()
            )

            artifacts = [name, *cls._extra_artifacts.get(name, [])]
            kwargs[name] = Contract(
                name,
                address,
                [f"configuration/artifacts/{a}.json" for a in artifacts],
            )

        return cls(**kwargs)


@frozen
class Epoch:
    voting_epoch: Callable[[int], VotingEpoch]
    reward_epoch: Callable[[int], RewardEpoch]
    voting_epoch_factory: VotingEpochFactory
    reward_epoch_factory: RewardEpochFactory


@frozen
class NotificationDiscord:
    webhook_url: list[str]


@frozen
class NotificationSlack:
    webhook_url: list[str]


@frozen
class TelegramBot:
    bot_token: str
    chat_id: str


@frozen
class NotificationTelegram:
    bot: list[TelegramBot]


@frozen
class NotificationGeneric:
    webhook_url: list[str]


@frozen
class Notification:
    discord: NotificationDiscord
    discord_embed: NotificationDiscord
    slack: NotificationSlack
    slack_embed: NotificationSlack
    telegram: NotificationTelegram
    generic: NotificationGeneric


@frozen
class MetricsConfig:
    enabled: bool
    port: int
    address: str


@frozen
class Configuration:
    identity_address: ChecksumAddress
    chain_id: int
    contracts: Contracts
    rpc_url: str
    p_chain_rpc_url: str
    epoch: Epoch
    notification: Notification
    fee_threshold: int
    metrics: MetricsConfig
    log_level: str
    max_block_range: int
    false_positive_threshold: float | None
    suppress_ftso_missing_feed: bool
