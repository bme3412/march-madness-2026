"""
Massey Ordinals feature engineering.

Extracts predictive features from 100+ ranking systems in MMasseyOrdinals.csv.
Key insight: Teams where systems disagree are high-variance — potential upsets.
"""

import numpy as np
import pandas as pd
from typing import Optional


# Known predictive systems (from Kaggle forums & historical analysis)
TOP_SYSTEMS = ['POM', 'SAG', 'MOR', 'DOL', 'COL', 'RTH', 'WOL', 'AP']


def load_massey_ordinals(filepath: str) -> pd.DataFrame:
    """Load Massey ordinals with optimized dtypes for 5.8M rows."""
    return pd.read_csv(
        filepath,
        dtype={
            'Season': 'int16',
            'RankingDayNum': 'int16',
            'SystemName': 'category',
            'TeamID': 'int16',
            'OrdinalRank': 'int16',
        }
    )


def get_final_rankings(massey_df: pd.DataFrame) -> pd.DataFrame:
    """Get the final ranking for each system per team per season.

    Uses the last available ranking day before tournament.
    """
    # Get max day per season/system/team
    idx = massey_df.groupby(['Season', 'SystemName', 'TeamID'])['RankingDayNum'].idxmax()
    return massey_df.loc[idx].reset_index(drop=True)


def build_massey_features(massey_df: pd.DataFrame) -> pd.DataFrame:
    """Build team-season features from Massey ordinals.

    Returns DataFrame with one row per (Season, TeamID) containing:
    - ConsensusRank: Median rank across all systems
    - RankVolatility: Std dev of ranks (high = polarizing team)
    - RankSpread: Best rank - Worst rank
    - TopSystemComposite: Average of top predictive systems
    - Top25Count: Number of systems ranking team in top 25
    - Top10Count: Number of systems ranking team in top 10
    """
    print("  Building Massey features from ordinals...")

    # Get final rankings
    final = get_final_rankings(massey_df)

    # Group by Season, TeamID
    grouped = final.groupby(['Season', 'TeamID'])['OrdinalRank']

    features = pd.DataFrame({
        'Season': grouped.first().index.get_level_values('Season'),
        'TeamID': grouped.first().index.get_level_values('TeamID'),
        'ConsensusRank': grouped.median().values,
        'RankVolatility': grouped.std().values,
        'RankSpread': (grouped.max() - grouped.min()).values,
        'BestRank': grouped.min().values,
        'WorstRank': grouped.max().values,
        'Top25Count': (grouped.apply(lambda x: (x <= 25).sum())).values,
        'Top10Count': (grouped.apply(lambda x: (x <= 10).sum())).values,
    })

    # Top system composite (average of known predictive systems)
    top_sys = final[final['SystemName'].isin(TOP_SYSTEMS)]
    if len(top_sys) > 0:
        top_composite = top_sys.groupby(['Season', 'TeamID'])['OrdinalRank'].mean()
        top_composite = top_composite.reset_index()
        top_composite.columns = ['Season', 'TeamID', 'TopSystemComposite']
        features = features.merge(top_composite, on=['Season', 'TeamID'], how='left')
    else:
        features['TopSystemComposite'] = features['ConsensusRank']

    # Fill NaN for teams not in top systems
    features['TopSystemComposite'] = features['TopSystemComposite'].fillna(
        features['ConsensusRank']
    )

    print(f"  Massey features: {len(features):,} team-seasons")
    return features


def build_late_season_trajectory(massey_df: pd.DataFrame,
                                  early_day: int = 100,
                                  late_day: int = 130) -> pd.DataFrame:
    """Calculate rank trajectory from mid-season to late-season.

    Positive trajectory = team is rising in rankings (improving).
    Negative trajectory = team is falling (slumping).
    """
    print(f"  Computing rank trajectory (day {early_day} → {late_day})...")

    # Get rankings near the target days
    def get_rank_at_day(df, target_day):
        # Find closest available day
        df = df.copy()
        df['DayDiff'] = (df['RankingDayNum'] - target_day).abs()
        idx = df.groupby(['Season', 'SystemName', 'TeamID'])['DayDiff'].idxmin()
        return df.loc[idx][['Season', 'TeamID', 'SystemName', 'OrdinalRank']]

    early = get_rank_at_day(massey_df[massey_df['RankingDayNum'] <= early_day + 10], early_day)
    late = get_rank_at_day(massey_df[massey_df['RankingDayNum'] >= late_day - 10], late_day)

    # Merge and compute change
    merged = early.merge(
        late,
        on=['Season', 'TeamID', 'SystemName'],
        suffixes=('_early', '_late')
    )

    # Negative change = improvement (rank went down = got better)
    merged['RankChange'] = merged['OrdinalRank_early'] - merged['OrdinalRank_late']

    # Aggregate across systems
    trajectory = merged.groupby(['Season', 'TeamID']).agg(
        RankTrajectory=('RankChange', 'mean'),  # Positive = improving
        TrajectoryVolatility=('RankChange', 'std'),
    ).reset_index()

    trajectory['TrajectoryVolatility'] = trajectory['TrajectoryVolatility'].fillna(0)

    print(f"  Trajectory features: {len(trajectory):,} team-seasons")
    return trajectory


def build_system_agreement(massey_df: pd.DataFrame,
                           threshold: int = 25) -> pd.DataFrame:
    """Calculate how many ranking systems agree on a team being elite.

    Higher agreement = more certainty about team quality.
    Lower agreement = potential for surprise (upset candidate or dark horse).
    """
    final = get_final_rankings(massey_df)

    # Count systems per team
    total_systems = final.groupby(['Season', 'TeamID'])['SystemName'].count()
    top_systems = final[final['OrdinalRank'] <= threshold].groupby(
        ['Season', 'TeamID']
    )['SystemName'].count()

    agreement = pd.DataFrame({
        'Season': total_systems.index.get_level_values('Season'),
        'TeamID': total_systems.index.get_level_values('TeamID'),
        'TotalSystems': total_systems.values,
    })

    top_systems = top_systems.reset_index()
    top_systems.columns = ['Season', 'TeamID', 'SystemsInTop25']

    agreement = agreement.merge(top_systems, on=['Season', 'TeamID'], how='left')
    agreement['SystemsInTop25'] = agreement['SystemsInTop25'].fillna(0)
    agreement['AgreementPct'] = agreement['SystemsInTop25'] / agreement['TotalSystems']

    return agreement[['Season', 'TeamID', 'AgreementPct', 'SystemsInTop25']]


def get_all_massey_features(massey_df: pd.DataFrame) -> pd.DataFrame:
    """Build all Massey-derived features and merge them.

    Returns single DataFrame with all features per (Season, TeamID).
    """
    # Core features
    core = build_massey_features(massey_df)

    # Trajectory
    trajectory = build_late_season_trajectory(massey_df)

    # Agreement
    agreement = build_system_agreement(massey_df)

    # Merge all
    features = core.merge(trajectory, on=['Season', 'TeamID'], how='left')
    features = features.merge(agreement, on=['Season', 'TeamID'], how='left')

    # Fill NaN
    features = features.fillna(0)

    return features


if __name__ == "__main__":
    # Test with sample data
    import os

    massey_path = "data/kaggle/MMasseyOrdinals.csv"
    if os.path.exists(massey_path):
        print("Loading Massey ordinals...")
        massey = load_massey_ordinals(massey_path)
        print(f"Loaded {len(massey):,} rows")
        print(f"Systems: {massey['SystemName'].nunique()}")
        print(f"Seasons: {massey['Season'].min()} - {massey['Season'].max()}")

        features = get_all_massey_features(massey)
        print(f"\nFeature columns: {list(features.columns)}")
        print(features.head(10))
    else:
        print(f"File not found: {massey_path}")
