from unittest.mock import Mock

import pytest
import requests

from f1outcome.data.jolpica import JolpicaClient


def test_retries_training_disconnect_timeout_and_upstream_503(tmp_path, monkeypatch):
    sleep = Mock()
    monkeypatch.setattr("f1outcome.data.jolpica.time.sleep", sleep)
    ok = Mock(status_code=200)
    ok.json.return_value = {"fresh": True}
    client = JolpicaClient("https://example.test", tmp_path, min_interval_s=0)
    client.session.get = Mock(side_effect=[
        requests.ConnectionError("remote disconnected"),
        requests.Timeout("read timed out"),
        Mock(status_code=503, headers={}),
        ok,
    ])
    assert client.get_json("2026/23/results.json") == {"fresh": True}
    assert client.get_json("2026/23/results.json") == {"fresh": True}
    assert client.session.get.call_count == 4
    assert sleep.call_count == 3


@pytest.mark.parametrize("status", [404, 503])
def test_http_failures_are_not_cached_or_retried_forever(tmp_path, monkeypatch, status):
    sleep = Mock()
    monkeypatch.setattr("f1outcome.data.jolpica.time.sleep", sleep)
    response = requests.Response()
    response.status_code = status
    client = JolpicaClient("https://example.test", tmp_path, min_interval_s=0, max_retries=2)
    client.session.get = Mock(return_value=response)
    with pytest.raises(requests.HTTPError):
        client.get_json("missing.json")
    retries = 2 if status == 503 else 0
    assert client.session.get.call_count == 1 + retries
    assert sleep.call_count == retries
    assert not list(tmp_path.glob("*.json"))
