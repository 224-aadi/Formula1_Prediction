from datetime import datetime, timezone
import json
import os
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from f1outcome.api import app as app_module
from f1outcome.data import schedule
from f1outcome.data.jolpica import JolpicaClient
from f1outcome.data.live_builder import LiveBuilder


def race(rnd, date, time, name):
    return {"round": str(rnd), "date": date, "time": time, "raceName": name,
            "Circuit": {"circuitId": "sepang", "circuitName": "Sepang International Circuit"}}


@pytest.fixture
def calendar(monkeypatch):
    payload = {"MRData": {"RaceTable": {"Races": [
        race(15, "2026-09-26", "11:00:00Z", "Azerbaijan Grand Prix"),
        race(16, "2026-10-04", "07:00:00Z", "Bahrain Grand Prix in Malaysia"),
        race(17, "2026-10-11", "12:00:00Z", "Singapore Grand Prix"),
    ]}}}
    monkeypatch.setattr(JolpicaClient, "get_json", lambda self, path, params=None: payload)
    return schedule.get_schedule(2026)


@pytest.mark.parametrize("now, expected", [
    ("2026-09-26T10:59:59+00:00", 15),
    ("2026-09-26T11:00:00+00:00", 16),
    ("2026-10-03T23:00:00+00:00", 16),
    ("2026-10-04T06:59:59+00:00", 16),
    ("2026-10-04T07:00:00+00:00", 17),
    ("2026-12-31T12:00:00+00:00", None),
])
def test_next_race_uses_utc_start_time(calendar, now, expected):
    result = schedule.next_race(calendar, datetime.fromisoformat(now))
    assert (result["round"] if result else None) == expected


def test_default_season_uses_clock_not_dataset(monkeypatch, calendar):
    monkeypatch.setattr(app_module, "utc_now", lambda: datetime(2026, 10, 3, tzinfo=timezone.utc))
    def get_calendar(season):
        assert season == 2026
        return calendar
    monkeypatch.setattr(app_module, "get_schedule", get_calendar)
    monkeypatch.setattr(app_module, "get_dataset", Mock(side_effect=AssertionError("Must not select from dataset")))
    monkeypatch.setattr(app_module, "predict_live", lambda **kwargs: {
        "raceId": f"{kwargs['season']}_{kwargs['round']}", "order": [], "alpha": 5,
        "p_dnf_cap": .3, "mode": kwargs["mode"], "prediction_type": "live_qualifying",
        "sources": {}, "warnings": [], "form_cutoff_raceId": "2026_15",
    })
    response = TestClient(app_module.app).get("/predict/next")
    assert response.status_code == 200
    assert response.json()["raceId"] == "2026_16"
    assert response.json()["warnings"] == []


def test_no_next_race_after_season_end(monkeypatch, calendar):
    monkeypatch.setattr(app_module, "get_schedule", lambda season: calendar)
    monkeypatch.setattr(app_module, "utc_now", lambda: datetime(2026, 12, 31, tzinfo=timezone.utc))
    response = TestClient(app_module.app).get("/predict/next?season=2026")
    assert response.status_code == 404
    assert "No upcoming race" in response.json()["detail"]


def test_calendar_outage_does_not_predict_an_old_race(monkeypatch):
    monkeypatch.setattr(app_module, "get_schedule", Mock(side_effect=RuntimeError("Provider unavailable")))
    client = TestClient(app_module.app)
    assert client.get("/schedule?season=2026").status_code == 503
    assert client.get("/predict/next?season=2026").status_code == 503


def test_schedule_endpoint_includes_updated_venue(monkeypatch, calendar):
    monkeypatch.setattr(app_module, "get_schedule", lambda season: calendar)
    response = TestClient(app_module.app).get("/schedule?season=2026")
    assert response.status_code == 200
    assert response.json()[1]["circuitName"] == "Sepang International Circuit"
    assert response.json()[1]["raceName"] == "Bahrain Grand Prix in Malaysia"


def test_schedule_accepts_historical_seasons_shown_in_ui(monkeypatch):
    monkeypatch.setattr(app_module, "get_schedule", lambda season: [])
    assert TestClient(app_module.app).get("/schedule?season=2019").status_code == 200


def test_expired_empty_qualifying_cache_is_refetched(tmp_path):
    client = JolpicaClient("https://example.test", tmp_path, cache_ttl_s=300)
    cached = tmp_path / "2026_16_qualifying.json"
    cached.write_text(json.dumps({"old": True}))
    os.utime(cached, (1, 1))
    response = Mock(status_code=200)
    response.json.return_value = {"fresh": True}
    client.session.get = Mock(return_value=response)
    assert client.get_json("2026/16/qualifying.json") == {"fresh": True}
    assert client.get_json("2026/16/qualifying.json") == {"fresh": True}
    client.session.get.assert_called_once()


def test_qualifying_keeps_race_name_and_22_driver_grid(monkeypatch):
    from f1outcome.data import live_builder
    builder = LiveBuilder.__new__(LiveBuilder)
    metadata = race(16, "2026-10-04", "07:00:00Z", "Bahrain Grand Prix in Malaysia")
    metadata["QualifyingResults"] = [
        {"Driver": {"driverId": f"driver_{i}", "givenName": "Driver", "familyName": str(i)},
         "Constructor": {"constructorId": f"team_{i // 2}"}, "position": str(i), "Q1": "1:30.000"}
        for i in range(1, 23)
    ]
    builder.client = Mock()
    builder.client.get_json.return_value = {"MRData": {"RaceTable": {"Races": [metadata]}}}
    monkeypatch.setattr(live_builder, "get_weather_flag", lambda *args: 0)
    frame = builder.fetch_live_qualifying(2026, 16)
    assert len(frame) == 22
    assert frame["raceName"].unique().tolist() == ["Bahrain Grand Prix in Malaysia"]


def test_official_2027_fallback_when_upstream_has_not_published(monkeypatch):
    monkeypatch.setattr(JolpicaClient, "get_json", lambda *args, **kwargs: {
        "MRData": {"RaceTable": {"Races": []}},
    })
    races = schedule.get_schedule(2027)
    assert len(races) == 24
    assert races[0]["raceName"] == "Bahrain Grand Prix"
    assert races[0]["startTime"] == "2027-03-14T15:00:00+00:00"
    assert races[0]["source"] == "official_2027_snapshot"
    assert races[21]["startTime"] == "2027-11-21T04:00:00+00:00"
    assert schedule.get_schedule(2028) == []


def test_2027_live_provider_takes_precedence(monkeypatch):
    monkeypatch.setattr(JolpicaClient, "get_json", lambda *args, **kwargs: {
        "MRData": {"RaceTable": {"Races": [race(1, "2027-03-14", "16:00:00Z", "Updated Bahrain")]}},
    })
    assert schedule.get_schedule(2027)[0]["startTime"] == "2027-03-14T16:00:00+00:00"


@pytest.mark.parametrize("now, target", [
    ("2026-12-20T20:42:00+00:00", "2027_1"),
    ("2027-01-01T00:00:00+00:00", "2027_1"),
    ("2027-03-14T15:00:00+00:00", "2027_2"),
])
def test_next_race_rolls_over_by_utc_clock(monkeypatch, calendar, now, target):
    from f1outcome.data.calendar_2027 import official_2027_schedule
    monkeypatch.setattr(app_module, "utc_now", lambda: datetime.fromisoformat(now))
    monkeypatch.setattr(app_module, "get_schedule",
                        lambda season: calendar if season == 2026 else official_2027_schedule())
    client = TestClient(app_module.app)
    assert client.get("/schedule/next").json()["raceId"] == target
    assert client.get("/schedule/next?season=2026").status_code == 404


def test_unscoped_next_prediction_preserves_calendar_season(monkeypatch, calendar):
    from f1outcome.data.calendar_2027 import official_2027_schedule
    monkeypatch.setattr(app_module, "utc_now", lambda: datetime(2026, 12, 20, tzinfo=timezone.utc))
    monkeypatch.setattr(app_module, "get_schedule",
                        lambda season: calendar if season == 2026 else official_2027_schedule())
    predict = Mock(return_value={
        "raceId": "2027_1", "order": [], "alpha": 5, "p_dnf_cap": .3,
        "mode": "subtract_cap", "prediction_type": "pre_qualifying_forecast",
        "sources": {}, "warnings": [], "form_cutoff_raceId": "2026_17",
    })
    monkeypatch.setattr(app_module, "predict_live", predict)
    response = TestClient(app_module.app).get("/predict/next")
    assert response.status_code == 200
    assert response.json()["raceName"] == "Bahrain Grand Prix"
    predict.assert_called_once_with(season=2027, round=1, mode="subtract_cap",
                                    allow_prequalifying=True)


@pytest.mark.parametrize(("rnd", "official_start"), [
    (7, "2027-05-23T19:00:00+00:00"),
    (8, "2027-06-06T13:00:00+00:00"),
    (9, "2027-06-20T14:00:00+00:00"),
    (10, "2027-07-04T14:00:00+00:00"),
    (19, "2027-10-24T20:00:00+00:00"),
])
def test_official_calendar_preserves_venue_local_start(rnd, official_start):
    from datetime import timedelta
    from f1outcome.data.calendar_2027 import official_2027_schedule

    races = official_2027_schedule()
    start = datetime.fromisoformat(official_start)
    assert races[rnd - 1]["startTime"] == official_start
    assert schedule.next_race(races, start - timedelta(seconds=1))["round"] == rnd
    assert schedule.next_race(races, start)["round"] == rnd + 1
