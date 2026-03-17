"""
Data loading and merging utilities for March Madness prediction.

Handles:
- Kaggle competition CSVs (35 files)
- External supplementary datasets (Nishaan Amin, etc.)
- Data validation and schema checks
"""

import os
from pathlib import Path
from typing import Optional

import pandas as pd


# Expected Kaggle competition files (Men's tournament focus)
KAGGLE_FILES = {
    "teams": "MTeams.csv",
    "seasons": "MSeasons.csv",
    "seeds": "MNCAATourneySeeds.csv",
    "regular_results": "MRegularSeasonCompactResults.csv",
    "regular_detailed": "MRegularSeasonDetailedResults.csv",
    "tourney_results": "MNCAATourneyCompactResults.csv",
    "tourney_detailed": "MNCAATourneyDetailedResults.csv",
    "conferences": "MTeamConferences.csv",
    "conference_tourney": "MConferenceTourneyGames.csv",
    "massey": "MMasseyOrdinals.csv",
    "game_cities": "MGameCities.csv",
    "cities": "Cities.csv",
    "secondary_tourney": "MSecondaryTourneyTeams.csv",
    "secondary_compact": "MSecondaryTourneyCompactResults.csv",
}

# Women's tournament files follow same pattern with 'W' prefix
WOMEN_FILES = {k: v.replace("M", "W", 1) for k, v in KAGGLE_FILES.items() if k != "cities"}


class MarchMadnessData:
    """Central data manager for all March Madness datasets."""

    def __init__(
        self,
        kaggle_dir: str = "data/kaggle",
        external_dir: str = "data/external",
        processed_dir: str = "data/processed",
    ):
        self.kaggle_dir = Path(kaggle_dir)
        self.external_dir = Path(external_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self._data: dict[str, pd.DataFrame] = {}

    def load_kaggle(self, gender: str = "mens") -> dict[str, pd.DataFrame]:
        """Load all Kaggle competition CSVs for the specified gender.

        Args:
            gender: 'mens' or 'womens'

        Returns:
            Dict mapping dataset name to DataFrame
        """
        files = KAGGLE_FILES if gender == "mens" else WOMEN_FILES

        for name, filename in files.items():
            filepath = self.kaggle_dir / filename
            if filepath.exists():
                self._data[name] = pd.read_csv(filepath)
                print(f"  ✓ {name}: {len(self._data[name]):,} rows — {filename}")
            else:
                print(f"  ✗ {name}: NOT FOUND — {filename}")

        return self._data

    def load_external(self) -> dict[str, pd.DataFrame]:
        """Load supplementary datasets from external sources."""
        external_data = {}

        for f in sorted(self.external_dir.glob("*.csv")):
            key = f.stem.lower().replace(" ", "_").replace("-", "_")
            external_data[key] = pd.read_csv(f)
            print(f"  ✓ {key}: {len(external_data[key]):,} rows")

        self._data.update(external_data)
        return external_data

    def get(self, name: str) -> Optional[pd.DataFrame]:
        """Get a loaded dataset by name."""
        return self._data.get(name)

    def list_loaded(self) -> list[str]:
        """List all loaded dataset names."""
        return list(self._data.keys())

    def build_team_season_stats(self) -> pd.DataFrame:
        """Build aggregated team-season statistics from detailed game results.

        This is the foundation for feature engineering — one row per team per season
        with aggregated stats from all regular season games.
        """
        detailed = self._data.get("regular_detailed")
        if detailed is None:
            raise ValueError("Regular season detailed results not loaded. Call load_kaggle() first.")

        # Winning team stats
        win_cols = {
            "Season": "Season", "WTeamID": "TeamID",
            "WScore": "Score", "WFGM": "FGM", "WFGA": "FGA",
            "WFGM3": "FGM3", "WFGA3": "FGA3",
            "WFTM": "FTM", "WFTA": "FTA",
            "WOR": "OR", "WDR": "DR",
            "WAst": "Ast", "WTO": "TO",
            "WStl": "Stl", "WBlk": "Blk", "WPF": "PF",
            "LScore": "OppScore",
        }
        wins = detailed.rename(columns=win_cols)[list(win_cols.values())].copy()
        wins["Win"] = 1
        wins["NumOT"] = detailed["NumOT"]

        # Losing team stats
        lose_cols = {
            "Season": "Season", "LTeamID": "TeamID",
            "LScore": "Score", "LFGM": "FGM", "LFGA": "FGA",
            "LFGM3": "FGM3", "LFGA3": "FGA3",
            "LFTM": "FTM", "LFTA": "FTA",
            "LOR": "OR", "LDR": "DR",
            "LAst": "Ast", "LTO": "TO",
            "LStl": "Stl", "LBlk": "Blk", "LPF": "PF",
            "WScore": "OppScore",
        }
        losses = detailed.rename(columns=lose_cols)[list(lose_cols.values())].copy()
        losses["Win"] = 0
        losses["NumOT"] = detailed["NumOT"]

        # Combine and aggregate
        all_games = pd.concat([wins, losses], ignore_index=True)

        agg_stats = all_games.groupby(["Season", "TeamID"]).agg(
            Games=("Win", "count"),
            Wins=("Win", "sum"),
            AvgScore=("Score", "mean"),
            AvgOppScore=("OppScore", "mean"),
            AvgFGM=("FGM", "mean"),
            AvgFGA=("FGA", "mean"),
            AvgFGM3=("FGM3", "mean"),
            AvgFGA3=("FGA3", "mean"),
            AvgFTM=("FTM", "mean"),
            AvgFTA=("FTA", "mean"),
            AvgOR=("OR", "mean"),
            AvgDR=("DR", "mean"),
            AvgAst=("Ast", "mean"),
            AvgTO=("TO", "mean"),
            AvgStl=("Stl", "mean"),
            AvgBlk=("Blk", "mean"),
            AvgPF=("PF", "mean"),
            TotalScore=("Score", "sum"),
            TotalOppScore=("OppScore", "sum"),
        ).reset_index()

        # Derived metrics
        agg_stats["WinPct"] = agg_stats["Wins"] / agg_stats["Games"]
        agg_stats["AvgPointDiff"] = agg_stats["AvgScore"] - agg_stats["AvgOppScore"]
        agg_stats["FGPct"] = agg_stats["AvgFGM"] / agg_stats["AvgFGA"]
        agg_stats["FG3Pct"] = agg_stats["AvgFGM3"] / agg_stats["AvgFGA3"]
        agg_stats["FTPct"] = agg_stats["AvgFTM"] / agg_stats["AvgFTA"]
        agg_stats["eFGPct"] = (agg_stats["AvgFGM"] + 0.5 * agg_stats["AvgFGM3"]) / agg_stats["AvgFGA"]

        # Possessions estimate (Dean Oliver formula)
        agg_stats["Possessions"] = (
            agg_stats["AvgFGA"]
            - agg_stats["AvgOR"]
            + agg_stats["AvgTO"]
            + 0.475 * agg_stats["AvgFTA"]
        )
        # Offensive & Defensive efficiency (per 100 possessions)
        agg_stats["OffEff"] = agg_stats["AvgScore"] / agg_stats["Possessions"] * 100
        agg_stats["DefEff"] = agg_stats["AvgOppScore"] / agg_stats["Possessions"] * 100
        agg_stats["NetEff"] = agg_stats["OffEff"] - agg_stats["DefEff"]
        agg_stats["EffRatio"] = agg_stats["OffEff"] / agg_stats["DefEff"]

        self._data["team_season_stats"] = agg_stats
        return agg_stats

    def merge_seeds(self, stats_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Merge tournament seed information into team-season stats."""
        if stats_df is None:
            stats_df = self._data.get("team_season_stats")
        seeds = self._data.get("seeds")

        if stats_df is None or seeds is None:
            raise ValueError("Need team_season_stats and seeds loaded.")

        # Parse seed string: e.g., "W01" -> region="W", seed_num=1
        seeds = seeds.copy()
        seeds["Region"] = seeds["Seed"].str[0]
        seeds["SeedNum"] = seeds["Seed"].str[1:3].astype(int)

        merged = stats_df.merge(
            seeds[["Season", "TeamID", "Region", "SeedNum"]],
            on=["Season", "TeamID"],
            how="left",
        )
        merged["InTourney"] = merged["SeedNum"].notna().astype(int)

        self._data["team_season_with_seeds"] = merged
        return merged

    def get_massey_summary(self, systems: Optional[list[str]] = None) -> pd.DataFrame:
        """Get summary Massey ordinal rankings for each team-season.

        The Massey ordinals contain 100+ ranking systems. This extracts
        the final ranking for each system per team per season.
        """
        massey = self._data.get("massey")
        if massey is None:
            raise ValueError("Massey ordinals not loaded.")

        # Get the last ranking day per season per system per team
        last_day = massey.groupby(["Season", "SystemName", "TeamID"])["RankingDayNum"].max()
        last_day = last_day.reset_index()

        massey_final = massey.merge(last_day, on=["Season", "SystemName", "TeamID", "RankingDayNum"])

        if systems:
            massey_final = massey_final[massey_final["SystemName"].isin(systems)]

        # Pivot to get one column per ranking system
        pivot = massey_final.pivot_table(
            index=["Season", "TeamID"],
            columns="SystemName",
            values="OrdinalRank",
            aggfunc="first",
        ).reset_index()

        pivot.columns.name = None

        self._data["massey_summary"] = pivot
        return pivot

    def save_processed(self, name: str, df: pd.DataFrame) -> Path:
        """Save a processed DataFrame to the processed directory."""
        path = self.processed_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"  💾 Saved {name}: {len(df):,} rows → {path}")
        return path


def quick_load(kaggle_dir: str = "data/kaggle") -> MarchMadnessData:
    """Quick-load the standard Kaggle data and build team stats."""
    data = MarchMadnessData(kaggle_dir=kaggle_dir)
    print("📂 Loading Kaggle competition data...")
    data.load_kaggle()
    print("\n📊 Building team-season statistics...")
    data.build_team_season_stats()
    print("\n🌱 Merging tournament seeds...")
    data.merge_seeds()
    print("\n✅ Data ready!")
    return data


if __name__ == "__main__":
    data = quick_load()
    for name in data.list_loaded():
        df = data.get(name)
        print(f"  {name}: {df.shape}")
