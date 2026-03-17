"""
Pool strategy for bracket differentiation.

In a 60-person pool, picking all favorites rarely wins.
This module identifies high-leverage contrarian picks.

Key data sources:
- Public Picks.csv: ESPN bracket pick percentages
- Heat Check Tournament Index.csv: Pool value metrics
- Model predictions: Our ensemble win probabilities
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


def load_public_picks(filepath: str = "data/external/Public Picks.csv") -> pd.DataFrame:
    """Load ESPN public pick percentages.

    Columns: YEAR, TEAM NO, TEAM, R64, R32, S16, E8, F4, FINALS
    Values are percentages (e.g., "96.12%" for Alabama R64)
    """
    df = pd.read_csv(filepath)

    # Parse percentage strings to floats
    pct_cols = ['R64', 'R32', 'S16', 'E8', 'F4', 'FINALS']
    for col in pct_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.rstrip('%').astype(float) / 100

    return df


def load_heat_check_index(filepath: str = "data/external/Heat Check Tournament Index.csv") -> pd.DataFrame:
    """Load Heat Check Tournament Index.

    Key columns:
    - POWER: Team strength rating
    - PATH: Bracket difficulty
    - POOL VALUE: Expected pool points
    - POWER-PATH: Differential (positive = favorable draw)
    """
    return pd.read_csv(filepath)


def calculate_contrarian_value(
    model_prob: float,
    public_prob: float,
    round_multiplier: float = 1.0,
) -> float:
    """Calculate expected contrarian value of a pick.

    Higher value when:
    1. Model disagrees with public (model sees upset potential)
    2. Public is heavily one-sided (more differentiation)
    3. Later rounds (higher point leverage)

    Args:
        model_prob: Our model's P(team wins)
        public_prob: ESPN public pick % for this team
        round_multiplier: Point multiplier for round (1.0 for R64, 2.0 for R32, etc.)

    Returns:
        Contrarian value score (higher = more valuable upset pick)
    """
    # Edge = how much more we like the team than public does
    edge = model_prob - public_prob

    # Differentiation = how contrarian this pick is
    differentiation = 1.0 - public_prob

    # Combined score
    return edge * differentiation * round_multiplier


def find_upset_candidates(
    model_probs: pd.DataFrame,
    public_picks: pd.DataFrame,
    seeds: pd.DataFrame,
    season: int,
    min_model_prob: float = 0.35,
    max_public_prob: float = 0.40,
) -> pd.DataFrame:
    """Find potential upset picks where model disagrees with public.

    Criteria:
    1. Model gives underdog at least min_model_prob chance
    2. Public picks the underdog less than max_public_prob
    3. Underdog is lower-seeded team

    Args:
        model_probs: DataFrame with TeamA, TeamB, Prob columns
        public_picks: ESPN public picks DataFrame
        seeds: Tournament seeds DataFrame
        season: Tournament year
        min_model_prob: Minimum model probability for underdog
        max_public_prob: Maximum public pick % (to ensure contrarian)

    Returns:
        DataFrame of upset candidates with contrarian value scores
    """
    # Parse seeds
    season_seeds = seeds[seeds['Season'] == season].copy()
    season_seeds['SeedNum'] = season_seeds['Seed'].str[1:3].astype(int)

    # Get public picks for this season
    season_public = public_picks[public_picks['YEAR'] == season].copy()

    # Merge seed info
    season_public = season_public.merge(
        season_seeds[['TeamID', 'SeedNum']],
        left_on='TEAM NO',
        right_on='TeamID',
        how='left'
    )

    candidates = []

    for _, row in model_probs.iterrows():
        team_a, team_b = row['TeamA'], row['TeamB']
        prob_a = row['Prob']  # P(TeamA wins)
        prob_b = 1 - prob_a

        # Get seeds
        seed_a = season_seeds[season_seeds['TeamID'] == team_a]['SeedNum'].values
        seed_b = season_seeds[season_seeds['TeamID'] == team_b]['SeedNum'].values

        if len(seed_a) == 0 or len(seed_b) == 0:
            continue

        seed_a, seed_b = seed_a[0], seed_b[0]

        # Identify underdog (higher seed number)
        if seed_a > seed_b:
            underdog, favorite = team_a, team_b
            underdog_prob = prob_a
            underdog_seed, favorite_seed = seed_a, seed_b
        else:
            underdog, favorite = team_b, team_a
            underdog_prob = prob_b
            underdog_seed, favorite_seed = seed_b, seed_a

        # Get public pick % for underdog in R64
        underdog_public = season_public[season_public['TEAM NO'] == underdog]
        if len(underdog_public) == 0:
            continue

        public_r64 = underdog_public['R64'].values[0]

        # Check criteria
        if underdog_prob >= min_model_prob and public_r64 <= max_public_prob:
            contrarian_value = calculate_contrarian_value(
                underdog_prob, public_r64, round_multiplier=1.0
            )

            candidates.append({
                'Underdog': underdog,
                'UnderdogSeed': underdog_seed,
                'Favorite': favorite,
                'FavoriteSeed': favorite_seed,
                'ModelProb': underdog_prob,
                'PublicPct': public_r64,
                'Edge': underdog_prob - public_r64,
                'ContrarianValue': contrarian_value,
            })

    candidates_df = pd.DataFrame(candidates)

    if len(candidates_df) > 0:
        candidates_df = candidates_df.sort_values('ContrarianValue', ascending=False)

    return candidates_df


def recommend_upsets(
    model_probs: pd.DataFrame,
    public_picks: pd.DataFrame,
    seeds: pd.DataFrame,
    teams: pd.DataFrame,
    season: int,
    pool_size: int = 60,
) -> dict:
    """Generate upset recommendations based on pool size.

    Pool size determines strategy:
    - Small (10-20): 1-2 safe upsets
    - Medium (20-50): 2-3 calculated upsets
    - Large (50-100): 3-4 contrarian picks

    Args:
        model_probs: Our model predictions
        public_picks: ESPN public picks
        seeds: Tournament seeds
        teams: Team names
        season: Tournament year
        pool_size: Number of people in pool

    Returns:
        Dict with upset recommendations and reasoning
    """
    # Find candidates
    candidates = find_upset_candidates(
        model_probs, public_picks, seeds, season,
        min_model_prob=0.35,
        max_public_prob=0.40,
    )

    # Determine number of upsets based on pool size
    if pool_size <= 20:
        n_upsets = 2
        strategy = "Conservative"
    elif pool_size <= 50:
        n_upsets = 3
        strategy = "Balanced"
    else:
        n_upsets = 4
        strategy = "Aggressive"

    # Select top upsets
    if len(candidates) > 0:
        selected = candidates.head(n_upsets)

        # Add team names
        team_names = teams.set_index('TeamID')['TeamName'].to_dict()
        selected['UnderdogName'] = selected['Underdog'].map(team_names)
        selected['FavoriteName'] = selected['Favorite'].map(team_names)
    else:
        selected = pd.DataFrame()

    return {
        'strategy': strategy,
        'pool_size': pool_size,
        'n_upsets': n_upsets,
        'candidates': candidates,
        'selected': selected,
    }


def print_recommendations(recommendations: dict):
    """Pretty-print upset recommendations."""
    print(f"\n🎯 Pool Strategy: {recommendations['strategy']}")
    print(f"   Pool size: {recommendations['pool_size']} people")
    print(f"   Recommended upsets: {recommendations['n_upsets']}")
    print("=" * 60)

    selected = recommendations['selected']

    if len(selected) == 0:
        print("   No strong upset candidates found.")
        return

    for i, (_, row) in enumerate(selected.iterrows(), 1):
        print(f"\n  {i}. ({row['UnderdogSeed']}) {row.get('UnderdogName', row['Underdog'])}")
        print(f"     over ({row['FavoriteSeed']}) {row.get('FavoriteName', row['Favorite'])}")
        print(f"     Model: {row['ModelProb']:.1%} | Public: {row['PublicPct']:.1%}")
        print(f"     Edge: +{row['Edge']:.1%} | Value: {row['ContrarianValue']:.3f}")


def build_differentiated_bracket(
    base_bracket: dict,
    upsets: pd.DataFrame,
    pool_size: int = 60,
) -> dict:
    """Modify base bracket to include strategic upsets.

    For 60-person pool:
    - 1-2 first round upsets (12v5, 11v6 matchups)
    - 1 Sweet 16 upset (dark horse to Elite 8)
    - 1 contrarian Final Four pick if model supports it

    Args:
        base_bracket: "Chalk" bracket (all favorites)
        upsets: Selected upset picks
        pool_size: Pool size for strategy

    Returns:
        Modified bracket with upsets incorporated
    """
    bracket = base_bracket.copy()

    # For each upset, modify the bracket
    for _, upset in upsets.iterrows():
        underdog = upset['Underdog']
        favorite = upset['Favorite']

        # Find and flip the matchup
        for key, game in bracket.items():
            if isinstance(game, dict):
                if game.get('pick') == favorite:
                    # Check if it's the right matchup
                    if (game.get('team_a') == underdog or game.get('team_b') == underdog):
                        game['pick'] = underdog
                        game['is_upset'] = True

    return bracket


if __name__ == "__main__":
    # Test the module
    print("Pool strategy module loaded.")
    print("Functions available:")
    print("  - load_public_picks()")
    print("  - find_upset_candidates()")
    print("  - recommend_upsets()")
    print("  - print_recommendations()")
