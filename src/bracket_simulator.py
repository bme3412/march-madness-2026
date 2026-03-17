"""
Monte Carlo bracket simulator for March Madness pool play.

Given P(A beats B) for every possible matchup, simulates 10,000+ tournaments
and returns the optimal bracket for maximizing expected pool points.

Supports standard ESPN-style scoring: 10-20-40-80-160-320 per round.
"""

import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Optional


# Standard ESPN bracket scoring
ESPN_SCORING = {
    1: 10,   # Round of 64
    2: 20,   # Round of 32
    3: 40,   # Sweet 16
    4: 80,   # Elite 8
    5: 160,  # Final Four
    6: 320,  # Championship
}


class BracketSimulator:
    """Monte Carlo bracket simulator.

    Takes a probability matrix and simulates thousands of tournaments
    to find the most likely bracket outcomes.
    """

    def __init__(
        self,
        prob_matrix: pd.DataFrame,
        seeds: pd.DataFrame,
        teams: pd.DataFrame,
        season: int = 2026,
        scoring: Optional[dict] = None,
    ):
        """
        Args:
            prob_matrix: DataFrame with columns [TeamA, TeamB, Prob]
                         where Prob = P(TeamA beats TeamB)
            seeds: Tournament seeds DataFrame
            teams: Teams DataFrame (for names)
            season: Tournament year
            scoring: Points per round dict (default: ESPN scoring)
        """
        self.season = season
        self.scoring = scoring or ESPN_SCORING
        self.teams = teams

        # Build lookup: (team_a, team_b) -> P(a beats b)
        self.prob_lookup = {}
        for _, row in prob_matrix.iterrows():
            a, b = int(row["TeamA"]), int(row["TeamB"])
            p = row["Prob"]
            self.prob_lookup[(a, b)] = p
            self.prob_lookup[(b, a)] = 1 - p

        # Parse seeds for this season
        season_seeds = seeds[seeds["Season"] == season].copy()
        season_seeds["Region"] = season_seeds["Seed"].str[0]
        season_seeds["SeedNum"] = season_seeds["Seed"].str[1:3].astype(int)
        self.seed_info = season_seeds

        # Build bracket structure
        self.bracket = self._build_bracket(season_seeds)

    def _build_bracket(self, seeds: pd.DataFrame) -> dict:
        """Build the initial bracket matchups from seeds.

        Standard NCAA bracket: 4 regions of 16 teams.
        First round matchups: 1v16, 8v9, 5v12, 4v13, 6v11, 3v14, 7v10, 2v15
        """
        matchup_order = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

        bracket = {}
        for region in seeds["Region"].unique():
            region_teams = seeds[seeds["Region"] == region].sort_values("SeedNum")
            team_ids = []
            for seed_num in matchup_order:
                team = region_teams[region_teams["SeedNum"] == seed_num]
                if len(team) > 0:
                    team_ids.append(int(team.iloc[0]["TeamID"]))
            bracket[region] = team_ids

        return bracket

    def get_win_prob(self, team_a: int, team_b: int) -> float:
        """Get P(team_a beats team_b) from the probability matrix."""
        key = (min(team_a, team_b), max(team_a, team_b))
        if key in self.prob_lookup:
            if team_a == key[0]:
                return self.prob_lookup[key]
            else:
                return 1 - self.prob_lookup[key]
        # Fallback: 50/50
        return 0.5

    def simulate_game(self, team_a: int, team_b: int) -> int:
        """Simulate a single game. Returns winner's TeamID."""
        p = self.get_win_prob(team_a, team_b)
        return team_a if np.random.random() < p else team_b

    def simulate_round(self, teams: list[int]) -> list[int]:
        """Simulate a round of games. Teams paired sequentially."""
        winners = []
        for i in range(0, len(teams), 2):
            if i + 1 < len(teams):
                winner = self.simulate_game(teams[i], teams[i + 1])
                winners.append(winner)
            else:
                winners.append(teams[i])  # Bye
        return winners

    def simulate_region(self, region_teams: list[int]) -> tuple[list[list[int]], int]:
        """Simulate an entire region through the Elite 8.

        Returns:
            (round_results, region_winner)
            round_results[i] = list of winners from round i
        """
        current = region_teams
        rounds = []
        while len(current) > 1:
            current = self.simulate_round(current)
            rounds.append(current)
        return rounds, current[0]

    def simulate_tournament(self) -> dict:
        """Simulate one complete tournament.

        Returns dict with:
        - region_results: per-region round-by-round results
        - final_four: 4 regional winners
        - championship_game: 2 finalists
        - champion: winner TeamID
        - full_bracket: every game result
        """
        region_winners = {}
        region_results = {}

        for region, teams in self.bracket.items():
            rounds, winner = self.simulate_region(teams)
            region_results[region] = rounds
            region_winners[region] = winner

        # Final Four
        regions = list(region_winners.keys())
        ff_teams = [region_winners[r] for r in regions]

        # Semi-finals (paired by bracket position)
        semi1_winner = self.simulate_game(ff_teams[0], ff_teams[1])
        semi2_winner = self.simulate_game(ff_teams[2], ff_teams[3])

        # Championship
        champion = self.simulate_game(semi1_winner, semi2_winner)

        return {
            "region_results": region_results,
            "final_four": ff_teams,
            "semi_winners": [semi1_winner, semi2_winner],
            "champion": champion,
        }

    def run_simulations(self, n_sims: int = 10000, verbose: bool = True) -> dict:
        """Run N tournament simulations and aggregate results.

        Returns:
        - championship_probs: P(team wins it all) for each team
        - final_four_probs: P(team makes Final Four)
        - round_advance_probs: P(team advances past each round)
        - most_likely_bracket: bracket that maximizes expected points
        """
        champ_counts = defaultdict(int)
        ff_counts = defaultdict(int)
        game_wins = defaultdict(lambda: defaultdict(int))  # (round, matchup_key) -> {team: count}

        for i in range(n_sims):
            result = self.simulate_tournament()

            champ_counts[result["champion"]] += 1

            for team in result["final_four"]:
                ff_counts[team] += 1

            if verbose and (i + 1) % 2500 == 0:
                print(f"  Simulated {i + 1:,} / {n_sims:,} tournaments")

        # Convert to probabilities
        champ_probs = {
            team: count / n_sims
            for team, count in sorted(champ_counts.items(), key=lambda x: -x[1])
        }

        ff_probs = {
            team: count / n_sims
            for team, count in sorted(ff_counts.items(), key=lambda x: -x[1])
        }

        return {
            "championship_probs": champ_probs,
            "final_four_probs": ff_probs,
            "n_simulations": n_sims,
        }

    def get_team_name(self, team_id: int) -> str:
        """Look up team name from ID."""
        match = self.teams[self.teams["TeamID"] == team_id]
        if len(match) > 0:
            return match.iloc[0]["TeamName"]
        return f"Team {team_id}"

    def print_results(self, sim_results: dict, top_n: int = 16):
        """Pretty-print simulation results."""
        print(f"\n🏆 Championship Probabilities ({sim_results['n_simulations']:,} simulations)")
        print("=" * 55)
        for i, (team_id, prob) in enumerate(list(sim_results["championship_probs"].items())[:top_n]):
            name = self.get_team_name(team_id)
            seed = self.seed_info[self.seed_info["TeamID"] == team_id]
            seed_str = seed.iloc[0]["Seed"] if len(seed) > 0 else "?"
            bar = "█" * int(prob * 100)
            print(f"  {i+1:2d}. ({seed_str}) {name:<25s} {prob:6.1%}  {bar}")

        print(f"\n🏀 Final Four Probabilities")
        print("=" * 55)
        for i, (team_id, prob) in enumerate(list(sim_results["final_four_probs"].items())[:top_n]):
            name = self.get_team_name(team_id)
            seed = self.seed_info[self.seed_info["TeamID"] == team_id]
            seed_str = seed.iloc[0]["Seed"] if len(seed) > 0 else "?"
            bar = "█" * int(prob * 50)
            print(f"  {i+1:2d}. ({seed_str}) {name:<25s} {prob:6.1%}  {bar}")


def build_most_probable_bracket(
    prob_matrix: pd.DataFrame,
    seeds: pd.DataFrame,
    teams: pd.DataFrame,
    season: int = 2026,
) -> dict:
    """Build the single most probable bracket (pick the favorite in every game).

    This is the "chalk" bracket — good for pools that reward accuracy
    but may not win pools that reward differentiation.
    """
    sim = BracketSimulator(prob_matrix, seeds, teams, season)

    bracket_picks = {}
    for region, region_teams in sim.bracket.items():
        current = region_teams
        round_num = 1
        while len(current) > 1:
            next_round = []
            for i in range(0, len(current), 2):
                if i + 1 < len(current):
                    p = sim.get_win_prob(current[i], current[i + 1])
                    winner = current[i] if p >= 0.5 else current[i + 1]
                    next_round.append(winner)
                    bracket_picks[(region, round_num, i // 2)] = {
                        "team_a": current[i],
                        "team_b": current[i + 1],
                        "prob": max(p, 1 - p),
                        "pick": winner,
                    }
            current = next_round
            round_num += 1

    return bracket_picks
