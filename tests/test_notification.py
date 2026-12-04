import logging
from typing import Any

import pytest
import requests

from observer import notification

TOKEN = "ZZtopsecrettoken"
URL = f"https://discord.com/api/webhooks/1234/{TOKEN}"


@pytest.fixture(autouse=True)
def _fresh_destination_state(monkeypatch: pytest.MonkeyPatch) -> None:
    # the per-destination health state is module level, give each test its own
    monkeypatch.setattr(notification, "_failing_destinations", set())


def _send(url: str = URL) -> requests.Response | None:
    return notification.notify(url, "POST", headers={}, json={"content": "x"})


def _responder(monkeypatch: pytest.MonkeyPatch, *results: int | Exception) -> None:
    remaining = list(results)

    def request(**kwargs: Any) -> requests.Response:
        result = remaining.pop(0)
        if isinstance(result, Exception):
            raise result
        response = requests.Response()
        response.status_code = result
        return response

    monkeypatch.setattr(requests, "request", request)


def test_the_first_send_failure_is_a_warning_and_the_next_is_debug(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _responder(
        monkeypatch,
        requests.ConnectionError("no route"),
        requests.ConnectionError("no route"),
    )

    with caplog.at_level(logging.DEBUG, logger=notification.LOGGER.name):
        assert _send() is None
        assert _send() is None

    levels = [r.levelno for r in caplog.records if "failed:" in r.message]
    assert levels == [logging.WARNING, logging.DEBUG]
    assert "ConnectionError" in caplog.records[0].message
    # the traceback stays available at debug
    assert any(r.exc_info for r in caplog.records)


def test_a_revoked_webhook_answering_401_is_a_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _responder(monkeypatch, 401, 401)

    with caplog.at_level(logging.DEBUG, logger=notification.LOGGER.name):
        _send()
        _send()

    levels = [r.levelno for r in caplog.records]
    assert levels == [logging.WARNING, logging.DEBUG]
    assert "HTTP 401" in caplog.records[0].message


def test_a_destination_that_works_again_is_reported_at_info(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _responder(monkeypatch, 500, 204, 204)

    with caplog.at_level(logging.DEBUG, logger=notification.LOGGER.name):
        _send()
        _send()
        _send()

    levels = [r.levelno for r in caplog.records]
    assert levels == [logging.WARNING, logging.INFO]
    assert "works again" in caplog.records[1].message


def test_a_webhook_url_is_never_logged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _responder(monkeypatch, 404, requests.Timeout("timed out"))

    with caplog.at_level(logging.DEBUG, logger=notification.LOGGER.name):
        _send()
        _send()

    assert caplog.records
    for record in caplog.records:
        assert TOKEN not in record.getMessage()
        assert URL not in record.getMessage()
    assert "discord.com" in caplog.records[0].message


def test_a_successful_send_logs_nothing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _responder(monkeypatch, 204)

    with caplog.at_level(logging.DEBUG, logger=notification.LOGGER.name):
        response = _send()

    assert response is not None
    assert response.status_code == 204
    assert not caplog.records
