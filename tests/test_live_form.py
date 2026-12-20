import pandas as pd
import pytest

from f1outcome.data.live_builder import LiveBuilder


def test_live_form_includes_finale_but_excludes_target_and_later_races():
    rows = []
    for season, rnd, finish in [
        (2026, 21, 15), (2026, 22, 10), (2026, 23, 1), (2027, 1, 22), (2027, 2, 22)
    ]:
        for driver, offset in [("a", 0), ("b", 1)]:
            rows.append(dict(
                driverId=driver, constructorId="team", season=season, round=rnd,
                raceId=f"{season}_{rnd}", finishPosition=finish + offset,
                points=25 if finish == 1 and not offset else 0,
                is_dnf=int(finish >= 15), is_mech_dnf=int(finish >= 15),
                driverFormAvgFinish=-1, teamFormAvgFinish=-1,  # shifted training values
            ))
    builder = LiveBuilder.__new__(LiveBuilder)
    builder.hist_df = pd.DataFrame(rows)
    drivers, teams, cutoff = builder._get_last_known_form(2027, 1)
    assert cutoff == "2026_23"
    driver_a = drivers.set_index("driverId").loc["a"]
    assert driver_a["driverFormAvgFinish"] == pytest.approx((15 + 10 + 1) / 3)
    assert driver_a["driverFormAvgPoints"] == pytest.approx(25 / 3)
    assert driver_a["driver_dnf_rate"] == pytest.approx(1 / 3)
    assert teams.iloc[0]["teamFormAvgFinish"] == pytest.approx((15.5 + 10.5 + 1.5) / 3)
