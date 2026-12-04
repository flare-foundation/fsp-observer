import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from configuration.types import FLARE_CONTRACT_REGISTRY_ABI, Contract, Contracts

ARTIFACTS = Path("configuration/artifacts")
ZERO_ADDRESS = "0x" + "00" * 20


def offline_contracts() -> dict[str, Contract]:
    # the registry lookup is the only rpc call, answer it with the zero address
    w = MagicMock()
    registry = w.eth.contract.return_value
    registry.functions.getContractAddressByName.return_value.call.return_value = (
        ZERO_ADDRESS
    )
    contracts = Contracts.get_contracts(w)
    return {a.name: getattr(contracts, a.name) for a in Contracts.__attrs_attrs__}  # type: ignore


def names_on_disk(contract: str, kind: str) -> set[str]:
    # read the artifact files directly, independent of how Contract parses them
    names = set()
    # the private map is read on purpose, to cross-check it against the files
    for a in [contract, *Contracts._extra_artifacts.get(contract, [])]:  # noqa: SLF001
        abi = json.loads((ARTIFACTS / f"{a}.json").read_text())["abi"]
        names |= {e["name"] for e in abi if e["type"] == kind}
    return names


CONTRACTS = offline_contracts()


@pytest.mark.parametrize("contract", CONTRACTS.values(), ids=CONTRACTS)
def test_contract_loads_functions_and_events(contract: Contract) -> None:
    functions = names_on_disk(contract.name, "function")
    assert functions
    assert set(contract.functions) == functions
    for function in contract.functions.values():
        assert len(function.signature) == 8

    assert set(contract.events) == names_on_disk(contract.name, "event")
    for signature, event in contract.events_by_signature.items():
        assert event.signature == signature
        assert len(signature) == 64


def test_registry_abi_has_address_lookup() -> None:
    names = {e["name"] for e in FLARE_CONTRACT_REGISTRY_ABI if e["type"] == "function"}
    assert "getContractAddressByName" in names
