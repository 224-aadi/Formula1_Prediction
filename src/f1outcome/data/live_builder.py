import pandas as pd
import numpy as np
import os
import tempfile
from pathlib import Path
from f1outcome.data.jolpica import JolpicaClient
from f1outcome.data.schedule import get_schedule
from f1outcome.data.fastf1_features import fastf1_driver_features, FastF1FeatureConfig, get_weather_flag
from f1outcome.data.build_dataset import _parse_time_to_ms, _to_int
from f1outcome.config import SETTINGS


DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "f1outcome_cache"

class LiveBuilder:
    """Builds a feature matrix for an emerging/upcoming race weekend."""
    def __init__(self, historical_parquet: str | Path):
        self.hist_df = pd.read_parquet(historical_parquet)
        cache_root = Path(os.environ.get("F1_CACHE_DIR", str(DEFAULT_CACHE_DIR)))
        self.client = JolpicaClient(
            base_url=SETTINGS.jolpica_base,
            cache_dir=cache_root / "jolpica",
            min_interval_s=0.2,
            cache_ttl_s=300,
            max_retries=1,
        )

    @staticmethod
    def _grid_bucket(grid):
        if pd.isna(grid) or grid <= 0:
            return 4
        if grid <= 3:
            return 1
        if grid <= 10:
            return 2
        if grid <= 20:
            return 3
        return 4

    @staticmethod
    def _is_street_circuit(circuit_id: str | None) -> int:
        street_circuits = {
            "monaco", "marina_bay", "baku", "jeddah", "miami", "las_vegas",
            "albert_park", "villeneuve", "sochi", "valencia", "adler", "detroit", "dallas"
        }
        return 1 if str(circuit_id).lower() in street_circuits else 0

    @staticmethod
    def _safety_car_probability(circuit_id: str | None) -> float:
        sc_heavy_circuits = {"monaco", "marina_bay", "baku", "jeddah", "albert_park", "miami", "las_vegas", "zandvoort"}
        sc_med_circuits = {"interlagos", "montreal", "suzuka", "spa", "imola", "nurburgring"}
        circuit = str(circuit_id).lower()
        if circuit in sc_heavy_circuits:
            return 0.85
        if circuit in sc_med_circuits:
            return 0.50
        return 0.20

    @staticmethod
    def _add_teammate_delta(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["teammateFormFinishDelta"] = 0.0

        for _, group_idx in df.groupby(["season", "round", "constructorId"], dropna=False).groups.items():
            group = df.loc[group_idx]
            for idx, row in group.iterrows():
                teammates = group[group["driverId"] != row["driverId"]]
                if not teammates.empty:
                    teammate_form = teammates["driverFormAvgFinish"].mean()
                    df.at[idx, "teammateFormFinishDelta"] = row["driverFormAvgFinish"] - teammate_form

        return df

    def fetch_race_metadata(self, season: int, rnd: int) -> dict:
        """Fetch scheduled race metadata. Works before results or qualifying exist."""
        race = next((race for race in get_schedule(season) if race["round"] == rnd), None)
        if race is None:
            raise ValueError(f"No scheduled race found for {season} Round {rnd}.")
        return {**race, "source": "fallback" if race.get("source") == "official_2027_snapshot" else "jolpica"}
        
    def _get_last_known_form(self, target_season: int, target_round: int) -> tuple[pd.DataFrame, pd.DataFrame, str]:
        """Extracts the most recent rolling form values for every driver and team strictly BEFORE the target race."""
        # Enforce strict no-leakage (Test 2)
        # Filter strictly before the target date
        hist = self.hist_df.copy()
        
        # We need races where (season < target_season) OR (season == target_season AND round < target_round)
        mask = (hist["season"] < target_season) | ((hist["season"] == target_season) & (hist["round"] < target_round))
        hist = hist[mask].sort_values(["season", "round"])
        
        if hist.empty:
            raise ValueError(f"No historical races found prior to {target_season} Round {target_round} for form calculation!")
            
        last_race_id = str(hist["raceId"].iloc[-1])
        
        # Training rows hold shifted, pre-race features. Reusing the latest
        # row would drop that race's result from the next forecast. Recompute
        # the same lookback windows over outcomes strictly before the target.
        driver_groups = hist.groupby("driverId", sort=False)
        driver_form = (
            driver_groups.tail(5).groupby("driverId", as_index=False)
            .agg(driverFormAvgFinish=("finishPosition", "mean"),
                 driverFormAvgPoints=("points", "mean"))
        )
        driver_rates = (
            driver_groups.tail(20).groupby("driverId", as_index=False)
            .agg(driver_dnf_rate=("is_dnf", "mean"),
                 driver_mech_dnf_rate=("is_mech_dnf", "mean"))
        )
        driver_form = driver_form.merge(driver_rates, on="driverId")

        team_races = (
            hist.groupby(["constructorId", "season", "round"], as_index=False)
            .agg(finish=("finishPosition", "mean"), points=("points", "mean"))
            .sort_values(["season", "round"])
        )
        team_form = (
            team_races.groupby("constructorId", sort=False).tail(5)
            .groupby("constructorId", as_index=False)
            .agg(teamFormAvgFinish=("finish", "mean"), teamFormAvgPoints=("points", "mean"))
        )
        team_rates = (
            hist.groupby("constructorId", sort=False).tail(20)
            .groupby("constructorId", as_index=False)
            .agg(team_dnf_rate=("is_dnf", "mean"),
                 team_mech_dnf_rate=("is_mech_dnf", "mean"))
        )
        team_form = team_form.merge(team_rates, on="constructorId")

        return driver_form, team_form, last_race_id
        
    def fetch_live_qualifying(self, season: int, rnd: int) -> pd.DataFrame:
        """Fetches the actual qualifying results for the upcoming race."""
        js = self.client.get_json(f"{season}/{rnd}/qualifying.json")
        races = js["MRData"]["RaceTable"]["Races"]
        if not races:
            raise ValueError(f"No qualifying data found for {season} Round {rnd}. Qualifying must be finished to predict the race!")
            
        q = races[0].get("QualifyingResults", [])
        if not q:
            raise ValueError(f"No qualifying results found for {season} Round {rnd}.")
        circuitId = races[0]["Circuit"]["circuitId"]
        
        rows = []
        for r in q:
            q1 = _parse_time_to_ms(r.get("Q1"))
            q2 = _parse_time_to_ms(r.get("Q2"))
            q3 = _parse_time_to_ms(r.get("Q3"))
            best = min([x for x in [q1, q2, q3] if x is not None], default=None)
            
            rows.append({
                "season": season,
                "round": rnd,
                "raceName": races[0].get("raceName"),
                "driverId": r["Driver"]["driverId"],
                "givenName": r["Driver"].get("givenName"),
                "familyName": r["Driver"].get("familyName"),
                "constructorId": r["Constructor"]["constructorId"],
                "qualiBestMs": best,
                "qualiPos": _to_int(r.get("position")),
                "grid": _to_int(r.get("position")), # Assume grid = qualiPos before penalties
                "circuitId": circuitId
            })
            
        df = pd.DataFrame(rows)
        
        # Calculate gaps
        pole = df["qualiBestMs"].min()
        if pd.isna(pole) or pole <= 0:
            df["qualiGapMs"] = None
            df["qualiGapPct"] = None
        else:
            df["qualiGapMs"] = df["qualiBestMs"] - pole
            df["qualiGapPct"] = df["qualiGapMs"] / pole
            
        df["grid_bucket"] = df["grid"].apply(self._grid_bucket)
        
        # Street circuit
        df["is_street_circuit"] = df["circuitId"].apply(self._is_street_circuit)
        df["track_sc_prob"] = df["circuitId"].apply(self._safety_car_probability)
        # Live weather from FastF1 (falls back to 0 for future/unavailable races)
        try:
            wet_flag = get_weather_flag(
                season,
                rnd,
                FastF1FeatureConfig(
                    cache_dir=Path(os.environ.get("F1_CACHE_DIR", str(DEFAULT_CACHE_DIR))) / "fastf1"
                ),
            )
        except Exception:
            wet_flag = 0
        df["is_wet_race"] = wet_flag
        # -------------------------------------
        
        df["trackId"] = 0 # Not used by model anymore
        
        # Normalze name for FastF1
        df["fullName_norm"] = (df["givenName"].fillna("") + df["familyName"].fillna("")).apply(
            lambda s: "".join(ch.lower() for ch in str(s) if ch.isalnum())
        )
        
        return df

    def build_prequalifying_forecast(self, season: int, rnd: int) -> tuple[pd.DataFrame, dict, list, str]:
        """Build a forecast before qualifying exists.

        This intentionally does not invent qualifying times. It uses the latest
        completed race roster, rolling form, reliability, neutral grid inputs,
        and scheduled track context so the model can produce a next-race view
        before the weekend sessions are available.
        """
        metadata = self.fetch_race_metadata(season, rnd)
        if metadata.get("source") == "empty" and not metadata.get("raceName"):
            raise ValueError(f"No scheduled race found for {season} Round {rnd}.")

        warnings_list = [
            "Pre-qualifying forecast: qualifying is not available yet, so grid and qualifying features are neutral.",
        ]
        sources = {
            "ergast": metadata.get("source") == "jolpica",
            "fastf1": False,
            "dataset_form": True,
            "pre_qualifying_forecast": True,
            "schedule_fallback": metadata.get("source") == "fallback",
        }
        if metadata.get("source") == "fallback":
            warnings_list.append("Race schedule metadata came from the built-in calendar fallback.")

        prior = self.hist_df[
            (self.hist_df["season"] < season) |
            ((self.hist_df["season"] == season) & (self.hist_df["round"] < rnd))
        ].copy()
        if prior.empty:
            raise ValueError(f"No historical races found prior to {season} Round {rnd} for forecast.")

        latest_keys = prior[["season", "round"]].drop_duplicates().sort_values(["season", "round"]).iloc[-1]
        latest_season = int(latest_keys["season"])
        latest_round = int(latest_keys["round"])
        latest_race_id = f"{latest_season}_{latest_round}"
        roster = prior[(prior["season"] == latest_season) & (prior["round"] == latest_round)].copy()
        roster = roster.drop_duplicates(subset=["driverId"], keep="last")
        if roster.empty:
            raise ValueError(f"No provisional roster available from {latest_race_id}.")

        warnings_list.append(f"Provisional entry list copied from latest completed race {latest_race_id}.")
        if len(roster) < 18:
            warnings_list.append(f"Provisional roster has only {len(roster)} drivers.")

        neutral_grid = 11
        circuit_id = metadata.get("circuitId")
        if circuit_id is None and "circuitId" in roster.columns and not roster["circuitId"].dropna().empty:
            circuit_id = roster["circuitId"].dropna().iloc[-1]

        base_cols = [
            "driverId", "givenName", "familyName", "constructorId", "constructorName", "fullName_norm"
        ]
        for col in base_cols:
            if col not in roster.columns:
                roster[col] = None

        df = roster[base_cols].copy()
        df["season"] = season
        df["round"] = rnd
        df["raceName"] = metadata.get("raceName")
        df["raceId"] = f"{season}_{rnd}"
        df["circuitId"] = circuit_id
        df["grid"] = neutral_grid
        df["qualiPos"] = neutral_grid
        df["qualiBestMs"] = np.nan
        df["qualiGapMs"] = np.nan
        df["qualiGapPct"] = np.nan
        df["grid_bucket"] = self._grid_bucket(neutral_grid)
        df["is_street_circuit"] = self._is_street_circuit(circuit_id)
        df["track_sc_prob"] = self._safety_car_probability(circuit_id)
        df["is_wet_race"] = 0
        df["trackId"] = 0

        missing_name = df["fullName_norm"].isna() | (df["fullName_norm"].astype(str) == "")
        df.loc[missing_name, "fullName_norm"] = (
            df.loc[missing_name, "givenName"].fillna("") + df.loc[missing_name, "familyName"].fillna("")
        ).apply(lambda s: "".join(ch.lower() for ch in str(s) if ch.isalnum()))

        driver_form, team_form, cutoff_id = self._get_last_known_form(season, rnd)
        df = df.merge(driver_form, on="driverId", how="left")
        df = df.merge(team_form, on="constructorId", how="left")
        df = self._add_teammate_delta(df)

        for c in ["q_s1_gap", "q_s2_gap", "q_s3_gap", "fp_longrun_gap"]:
            df[c] = float("nan")

        df.fillna({
            "driverFormAvgFinish": 15.0,
            "driverFormAvgPoints": 0.0,
            "teamFormAvgFinish": 15.0,
            "teamFormAvgPoints": 0.0,
            "driver_dnf_rate": 0.15,
            "driver_mech_dnf_rate": 0.05,
            "team_dnf_rate": 0.15,
            "team_mech_dnf_rate": 0.05,
            "teammateFormFinishDelta": 0.0,
        }, inplace=True)

        return df, sources, warnings_list, cutoff_id

    def build_upcoming_race(self, season: int, rnd: int, allow_prequalifying: bool = True) -> tuple[pd.DataFrame, dict, list, str]:
        """Assembles the complete feature matrix for X_pred. Returns (df, sources, warnings, cutoff_id)."""
        warnings_list = []
        sources = {"ergast": False, "fastf1": False, "dataset_form": True}
        
        # 1. Fetch live quali
        try:
            df = self.fetch_live_qualifying(season, rnd)
            sources["ergast"] = True
            
            # Sanity checks (Test 4)
            if not df.empty:
                max_grid = df["grid"].max()
                if max_grid > len(df) or max_grid < 1:
                    warnings_list.append(f"Grid position out of bounds: max {max_grid}")
                
                max_gap = df["qualiGapPct"].max()
                if max_gap is not None and max_gap > 0.1:
                    warnings_list.append(f"Warning: Huge quali gap detected: {max_gap:.2%} for some drivers.")
                    
        except Exception as e:
            if not allow_prequalifying:
                raise ValueError(f"Ergast Qualifying required to predict. Failed: {e}")
            df, sources, warnings_list, cutoff_id = self.build_prequalifying_forecast(season, rnd)
            warnings_list.insert(0, f"Qualifying fetch failed; using pre-qualifying forecast. Original error: {e}")
            return df, sources, warnings_list, cutoff_id
        
        # 2. Get historical rolling form
        driver_form, team_form, cutoff_id = self._get_last_known_form(season, rnd)
        
        df = df.merge(driver_form, on="driverId", how="left")
        df = df.merge(team_form, on="constructorId", how="left")
        
        # 3. Teammate Delta
        df = self._add_teammate_delta(df)
        
        # 4. Fetch Live FastF1
        cfg = FastF1FeatureConfig(
            cache_dir=Path(os.environ.get("F1_CACHE_DIR", str(DEFAULT_CACHE_DIR))) / "fastf1"
        )
        try:
            f1 = fastf1_driver_features(season, rnd, cfg)
            if not f1.empty:
                df = df.merge(f1, on="fullName_norm", how="left")
                sources["fastf1"] = True
                
                # Sanity checks for FastF1
                for c in ["q_s1_gap", "q_s2_gap", "q_s3_gap"]:
                    if c in df.columns:
                        negatives = df[df[c] < -1.0] # Massive negative gap
                        if not negatives.empty:
                            warnings_list.append(f"Suspicious FastF1 negative gap in {c} for {negatives['driverId'].tolist()}")
        except Exception as e:
            warnings_list.append(f"FastF1 fetch failed (fallback to Ergast used): {e}")
            
        # Ensure FastF1 empty columns exist
        for c in ["q_s1_gap", "q_s2_gap", "q_s3_gap", "fp_longrun_gap"]:
            if c not in df.columns:
                df[c] = float('nan')
                
        # Fill missing numeric forms with defaults if a true rookie appears
        df.fillna({
            "driverFormAvgFinish": 15.0,
            "driverFormAvgPoints": 0.0,
            "teamFormAvgFinish": 15.0,
            "teamFormAvgPoints": 0.0,
            "driver_dnf_rate": 0.15,
            "driver_mech_dnf_rate": 0.05,
            "team_dnf_rate": 0.15,
            "team_mech_dnf_rate": 0.05,
            "teammateFormFinishDelta": 0.0
        }, inplace=True)
        
        return df, sources, warnings_list, cutoff_id
