"""
Feature engineering for March Madness matchup prediction.

Builds pairwise features for every possible tournament matchup:
- Team A stats vs Team B stats
- Differentials (seed diff, efficiency diff, etc.)
- Derived features (upset propensity, momentum, luck)
"""

import numpy as np
import pandas as pd
from typing import Optional


def parse_seed(seed_str: str) -> int:
    """Parse seed string like 'W01' or 'X16a' to integer seed number."""
    return int(seed_str[1:3])


def build_matchup_features(
    team_stats: pd.DataFrame,
    tourney_results: pd.DataFrame,
    seeds: pd.DataFrame,
    massey_summary: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build pairwise matchup features for all historical tournament games.

    Convention: TeamA has the LOWER TeamID (matches Kaggle submission format).

    Args:
        team_stats: Team-season aggregated stats (from data_loader.build_team_season_stats)
        tourney_results: Historical tournament results (compact or detailed)
        seeds: Tournament seed assignments
        massey_summary: Optional Massey ordinal rankings

    Returns:
        DataFrame with one row per historical tournament game, featuring
        both teams' stats and computed differentials.
    """
    # Parse seeds
    seeds = seeds.copy()
    seeds["SeedNum"] = seeds["Seed"].apply(parse_seed)

    # Build matchup rows from tournament results
    # Convention: TeamA = lower TeamID
    matchups = []
    for _, row in tourney_results.iterrows():
        season = row["Season"]
        w_id, l_id = row["WTeamID"], row["LTeamID"]
        team_a = min(w_id, l_id)
        team_b = max(w_id, l_id)
        result = 1 if team_a == w_id else 0  # 1 if lower ID won

        matchups.append({
            "Season": season,
            "TeamA": team_a,
            "TeamB": team_b,
            "Result": result,  # P(lower ID wins)
        })

    matchups_df = pd.DataFrame(matchups)

    # Merge team stats for both teams
    stats_a = team_stats.add_prefix("A_").rename(columns={"A_Season": "Season", "A_TeamID": "TeamA"})
    stats_b = team_stats.add_prefix("B_").rename(columns={"B_Season": "Season", "B_TeamID": "TeamB"})

    merged = matchups_df.merge(stats_a, on=["Season", "TeamA"], how="left")
    merged = merged.merge(stats_b, on=["Season", "TeamB"], how="left")

    # Merge seeds
    seed_a = seeds[["Season", "TeamID", "SeedNum"]].rename(
        columns={"TeamID": "TeamA", "SeedNum": "A_Seed"}
    )
    seed_b = seeds[["Season", "TeamID", "SeedNum"]].rename(
        columns={"TeamID": "TeamB", "SeedNum": "B_Seed"}
    )
    merged = merged.merge(seed_a, on=["Season", "TeamA"], how="left")
    merged = merged.merge(seed_b, on=["Season", "TeamB"], how="left")

    # Merge Massey ordinals if available
    if massey_summary is not None:
        massey_a = massey_summary.add_prefix("A_").rename(
            columns={"A_Season": "Season", "A_TeamID": "TeamA"}
        )
        massey_b = massey_summary.add_prefix("B_").rename(
            columns={"B_Season": "Season", "B_TeamID": "TeamB"}
        )
        merged = merged.merge(massey_a, on=["Season", "TeamA"], how="left")
        merged = merged.merge(massey_b, on=["Season", "TeamB"], how="left")

    # --- DIFFERENTIAL FEATURES ---
    merged = compute_differentials(merged)

    return merged


def compute_differentials(df: pd.DataFrame) -> pd.DataFrame:
    """Compute A-minus-B differential features for all paired stats."""
    df = df.copy()

    # Core differentials (A - B perspective)
    diff_pairs = [
        ("SeedDiff", "A_Seed", "B_Seed"),  # Note: lower seed = better, so A_Seed - B_Seed
        ("WinPctDiff", "A_WinPct", "B_WinPct"),
        ("PointDiffDiff", "A_AvgPointDiff", "B_AvgPointDiff"),
        ("OffEffDiff", "A_OffEff", "B_OffEff"),
        ("DefEffDiff", "A_DefEff", "B_DefEff"),
        ("NetEffDiff", "A_NetEff", "B_NetEff"),
        ("EffRatioDiff", "A_EffRatio", "B_EffRatio"),
        ("FGPctDiff", "A_FGPct", "B_FGPct"),
        ("FG3PctDiff", "A_FG3Pct", "B_FG3Pct"),
        ("FTPctDiff", "A_FTPct", "B_FTPct"),
        ("eFGPctDiff", "A_eFGPct", "B_eFGPct"),
        ("ORDiff", "A_AvgOR", "B_AvgOR"),
        ("DRDiff", "A_AvgDR", "B_AvgDR"),
        ("AstDiff", "A_AvgAst", "B_AvgAst"),
        ("TODiff", "A_AvgTO", "B_AvgTO"),
        ("StlDiff", "A_AvgStl", "B_AvgStl"),
        ("BlkDiff", "A_AvgBlk", "B_AvgBlk"),
    ]

    for diff_name, col_a, col_b in diff_pairs:
        if col_a in df.columns and col_b in df.columns:
            df[diff_name] = df[col_a] - df[col_b]

    # Seed-based features
    if "A_Seed" in df.columns and "B_Seed" in df.columns:
        df["SeedDiff"] = df["A_Seed"] - df["B_Seed"]  # Negative = A is better seeded
        df["SeedSum"] = df["A_Seed"] + df["B_Seed"]
        df["SeedProduct"] = df["A_Seed"] * df["B_Seed"]

    return df


def compute_late_season_momentum(
    detailed_results: pd.DataFrame,
    last_n_games: int = 10,
) -> pd.DataFrame:
    """Compute late-season momentum features based on last N games.

    Returns one row per team per season with momentum metrics.
    """
    # Sort by day number to get chronological order
    df = detailed_results.sort_values(["Season", "DayNum"])

    # Build per-team game log
    records = []
    for _, row in df.iterrows():
        season, day = row["Season"], row["DayNum"]
        # Winner record
        records.append({
            "Season": season, "DayNum": day,
            "TeamID": row["WTeamID"],
            "PointDiff": row["WScore"] - row["LScore"],
            "Win": 1,
        })
        # Loser record
        records.append({
            "Season": season, "DayNum": day,
            "TeamID": row["LTeamID"],
            "PointDiff": row["LScore"] - row["WScore"],
            "Win": 0,
        })

    game_log = pd.DataFrame(records).sort_values(["Season", "TeamID", "DayNum"])

    # Get last N games per team per season
    last_n = game_log.groupby(["Season", "TeamID"]).tail(last_n_games)

    momentum = last_n.groupby(["Season", "TeamID"]).agg(
        Last10_WinPct=("Win", "mean"),
        Last10_AvgPointDiff=("PointDiff", "mean"),
        Last10_Games=("Win", "count"),
    ).reset_index()

    # Streak feature: count consecutive wins at end of season
    def get_streak(group):
        wins = group.sort_values("DayNum")["Win"].values
        streak = 0
        for w in reversed(wins):
            if w == 1:
                streak += 1
            else:
                break
        return streak

    streaks = game_log.groupby(["Season", "TeamID"]).apply(
        get_streak, include_groups=False
    ).reset_index(name="WinStreak")

    momentum = momentum.merge(streaks, on=["Season", "TeamID"], how="left")

    return momentum


def compute_upset_propensity(team_stats: pd.DataFrame, seeds: pd.DataFrame) -> pd.DataFrame:
    """Identify teams that over-perform relative to their seed.

    These are the potential Cinderellas — strong efficiency metrics
    despite being from smaller conferences or lower seeds.
    """
    seeds_parsed = seeds.copy()
    seeds_parsed["SeedNum"] = seeds_parsed["Seed"].apply(parse_seed)

    merged = team_stats.merge(
        seeds_parsed[["Season", "TeamID", "SeedNum"]],
        on=["Season", "TeamID"],
        how="inner",
    )

    # Teams where efficiency ranking far exceeds seed expectation
    # Higher NetEff with a high seed number = upset potential
    season_stats = merged.groupby("Season").agg(
        MeanNetEff=("NetEff", "mean"),
        StdNetEff=("NetEff", "std"),
    ).reset_index()

    merged = merged.merge(season_stats, on="Season")
    merged["NetEff_Z"] = (merged["NetEff"] - merged["MeanNetEff"]) / merged["StdNetEff"]
    merged["UpsetPropensity"] = merged["NetEff_Z"] * np.log(merged["SeedNum"] + 1)

    return merged[["Season", "TeamID", "SeedNum", "NetEff_Z", "UpsetPropensity"]]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Get the list of feature columns (excluding identifiers and target)."""
    exclude = {"Season", "TeamA", "TeamB", "Result", "InTourney"}
    return [c for c in df.columns if c not in exclude and df[c].dtype in ["float64", "int64"]]
