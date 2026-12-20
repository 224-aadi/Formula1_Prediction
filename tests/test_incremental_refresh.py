from unittest.mock import Mock

import pandas as pd
import pytest

from f1outcome.data.build_dataset import DatasetBuilder


def outcome(rnd):
    return pd.DataFrame([{
        "season": 2026, "round": rnd, "raceName": f"Race {rnd}",
        "driverId": d, "givenName": d, "familyName": d, "constructorId": "team",
        "constructorName": "Team", "grid": i, "finishPosition": i, "points": 25 - i,
        "status": "Finished", "circuitId": "spa", "track_sc_prob": .5, "is_wet_race": 0,
        "qualiPos": i, "qualiBestMs": 90_000 + i * 100,
    } for i, d in enumerate(("a", "b"), 1)])


def test_incremental_refresh_reuses_archive_and_rebuilds_form():
    builder = DatasetBuilder(Mock())
    builder.get_season_rounds = Mock(return_value=[1, 2, 3])
    builder.fetch_round_results = Mock(side_effect=lambda s, r: outcome(r).drop(columns=["qualiPos", "qualiBestMs"]))
    builder.fetch_round_qualifying = Mock(return_value=pd.DataFrame(
        columns=["season", "round", "driverId", "qualiBestMs", "qualiPos"]))
    seed = pd.concat([outcome(1), outcome(2)])
    seed["driverFormAvgFinish"] = 99  # Obsolete derived values must never carry forward.
    updated = builder.build([2026], seed=seed)
    assert [c.args for c in builder.fetch_round_results.call_args_list] == [(2026, 2), (2026, 3)]
    assert sorted(updated.raceId.unique()) == ["2026_1", "2026_2", "2026_3"]
    assert updated.query("round == 3 and driverId == 'a'")["driverFormAvgFinish"].iloc[0] == 1
    assert updated.query("round == 2")["qualiPos"].notna().all()


def test_incremental_refresh_refuses_partial_replacement_of_saved_race():
    builder = DatasetBuilder(Mock())
    builder.get_season_rounds = Mock(return_value=[1])
    builder.fetch_round_results = Mock(return_value=outcome(1).iloc[:1])
    with pytest.raises(ValueError, match="incomplete results"):
        builder.build([2026], seed=outcome(1))
