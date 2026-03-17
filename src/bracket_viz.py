"""
Clean bracket visualization for March Madness 2026.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Region info
REGION_NAMES = {'E': 'EAST', 'W': 'WEST', 'S': 'SOUTH', 'X': 'MIDWEST'}


def load_data(season=2026):
    """Load all bracket data."""
    seeds = pd.read_csv("data/kaggle/MNCAATourneySeeds.csv")
    teams = pd.read_csv("data/kaggle/MTeams.csv")

    seeds = seeds[seeds['Season'] == season].copy()
    seeds['Region'] = seeds['Seed'].str[0]
    seeds['SeedNum'] = seeds['Seed'].str[1:3].astype(int)
    seeds = seeds.merge(teams[['TeamID', 'TeamName']], on='TeamID', how='left')

    predictions = pd.read_csv("data/processed/predictions_2026.csv")

    champ_probs = None
    if Path("output/championship_probs.csv").exists():
        champ_probs = pd.read_csv("output/championship_probs.csv")

    return seeds, predictions, champ_probs


def get_prob(predictions, team_a, team_b):
    """Get P(team_a beats team_b)."""
    low, high = min(team_a, team_b), max(team_a, team_b)
    match = predictions[(predictions['TeamA'] == low) & (predictions['TeamB'] == high)]
    if len(match) == 0:
        return 0.5
    prob = match.iloc[0]['Prob']
    return prob if team_a == low else 1 - prob


def pick_winner(predictions, team_a, team_b):
    """Pick the winner based on model probability."""
    prob = get_prob(predictions, team_a['TeamID'], team_b['TeamID'])
    return (team_a, prob) if prob >= 0.5 else (team_b, 1 - prob)


def simulate_bracket(seeds, predictions):
    """Simulate the entire bracket."""
    results = {}

    matchup_order = [(1, 16), (8, 9), (5, 12), (4, 13), (6, 11), (3, 14), (7, 10), (2, 15)]

    for region in ['E', 'W', 'S', 'X']:
        region_seeds = seeds[seeds['Region'] == region]

        # Round of 64
        r64 = []
        for s1, s2 in matchup_order:
            t1 = region_seeds[region_seeds['SeedNum'] == s1]
            t2 = region_seeds[region_seeds['SeedNum'] == s2]
            if len(t1) > 0 and len(t2) > 0:
                winner, prob = pick_winner(predictions, t1.iloc[0], t2.iloc[0])
                r64.append({'team': winner.to_dict(), 'prob': prob})

        # Round of 32
        r32 = []
        for i in range(0, len(r64), 2):
            if i + 1 < len(r64):
                winner, prob = pick_winner(predictions,
                    pd.Series(r64[i]['team']), pd.Series(r64[i+1]['team']))
                r32.append({'team': winner.to_dict(), 'prob': prob})

        # Sweet 16
        s16 = []
        for i in range(0, len(r32), 2):
            if i + 1 < len(r32):
                winner, prob = pick_winner(predictions,
                    pd.Series(r32[i]['team']), pd.Series(r32[i+1]['team']))
                s16.append({'team': winner.to_dict(), 'prob': prob})

        # Elite 8
        e8 = []
        for i in range(0, len(s16), 2):
            if i + 1 < len(s16):
                winner, prob = pick_winner(predictions,
                    pd.Series(s16[i]['team']), pd.Series(s16[i+1]['team']))
                e8.append({'team': winner.to_dict(), 'prob': prob})

        results[region] = {
            'R64': r64, 'R32': r32, 'S16': s16, 'E8': e8
        }

    # Final Four
    ff = [results[r]['E8'][0]['team'] for r in ['E', 'W', 'S', 'X'] if results[r]['E8']]

    # Semifinals
    semi1, p1 = pick_winner(predictions, pd.Series(ff[0]), pd.Series(ff[1]))
    semi2, p2 = pick_winner(predictions, pd.Series(ff[2]), pd.Series(ff[3]))

    # Championship
    champ, pf = pick_winner(predictions, semi1, semi2)

    results['FinalFour'] = ff
    results['Semis'] = [semi1.to_dict(), semi2.to_dict()]
    results['Champion'] = champ.to_dict()

    return results


def print_bracket(results, seeds, champ_probs):
    """Print a clean, readable bracket."""

    champ = results['Champion']

    print()
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 18 + "MARCH MADNESS 2026 BRACKET" + " " * 24 + "║")
    print("║" + " " * 16 + "ML Ensemble Model Predictions" + " " * 23 + "║")
    print("╚" + "═" * 68 + "╝")
    print()

    # Champion
    print("  ╔" + "═" * 40 + "╗")
    print("  ║  🏆 PREDICTED CHAMPION                   ║")
    print(f"  ║     ({champ['SeedNum']}) {champ['TeamName']:<28s}  ║")
    print("  ╚" + "═" * 40 + "╝")
    print()

    # Final Four
    print("  ┌─────────────────────────────────────────┐")
    print("  │              FINAL FOUR                 │")
    print("  ├─────────────────────────────────────────┤")
    for team in results['FinalFour']:
        region = REGION_NAMES[team['Region']]
        print(f"  │  ({team['SeedNum']:2d}) {team['TeamName']:<22s} [{region:^8s}] │")
    print("  └─────────────────────────────────────────┘")
    print()

    # Championship probabilities
    if champ_probs is not None:
        merged = champ_probs.merge(seeds[['TeamID', 'SeedNum', 'Region']], on='TeamID', how='left')
        merged = merged.sort_values('ChampionshipProb', ascending=False).head(10)

        print("  ┌─────────────────────────────────────────┐")
        print("  │         CHAMPIONSHIP ODDS               │")
        print("  ├─────────────────────────────────────────┤")
        for i, (_, row) in enumerate(merged.iterrows(), 1):
            seed = int(row['SeedNum']) if pd.notna(row.get('SeedNum')) else 0
            name = row.get('TeamName', 'Unknown')
            prob = row.get('ChampionshipProb', 0) * 100
            bar = "█" * int(prob / 3)
            print(f"  │ {i:2d}. ({seed:2d}) {name:<16s} {prob:5.1f}% {bar:<10s} │")
        print("  └─────────────────────────────────────────┘")
        print()

    # Regional brackets
    for region in ['E', 'W', 'S', 'X']:
        print_region(results, seeds, region)


def print_region(results, seeds, region):
    """Print a single region bracket."""

    region_name = REGION_NAMES[region]
    region_seeds = seeds[seeds['Region'] == region].sort_values('SeedNum')
    region_results = results[region]

    e8_winner = region_results['E8'][0]['team'] if region_results['E8'] else None
    s16_winners = [r['team'] for r in region_results['S16']]
    r32_winners = [r['team'] for r in region_results['R32']]

    print(f"  ┌{'─' * 64}┐")
    print(f"  │  {region_name} REGION" + " " * (54 - len(region_name)) + "│")
    print(f"  ├{'─' * 64}┤")

    # Elite 8 winner
    if e8_winner:
        print(f"  │  🏀 Elite 8 Winner: ({e8_winner['SeedNum']}) {e8_winner['TeamName']:<30s}    │")

    print(f"  ├{'─' * 64}┤")
    print(f"  │  {'SEED':<6s} {'TEAM':<20s} {'R64':^6s} {'R32':^6s} {'S16':^6s} {'E8':^6s}  │")
    print(f"  ├{'─' * 64}┤")

    # Matchup order for display
    display_order = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]

    r64_winner_ids = [r['team']['TeamID'] for r in region_results['R64']]
    r32_winner_ids = [r['team']['TeamID'] for r in region_results['R32']]
    s16_winner_ids = [r['team']['TeamID'] for r in region_results['S16']]
    e8_winner_id = e8_winner['TeamID'] if e8_winner else None

    for seed_num in display_order:
        team_row = region_seeds[region_seeds['SeedNum'] == seed_num]
        if len(team_row) == 0:
            continue
        team = team_row.iloc[0]

        name = team['TeamName'][:18]
        tid = team['TeamID']

        r64 = "✓" if tid in r64_winner_ids else "✗"
        r32 = "✓" if tid in r32_winner_ids else ("·" if tid not in r64_winner_ids else "✗")
        s16 = "✓" if tid in s16_winner_ids else ("·" if tid not in r32_winner_ids else "✗")
        e8 = "✓" if tid == e8_winner_id else ("·" if tid not in s16_winner_ids else "✗")

        # Highlight advancing teams
        marker = "→" if tid in r64_winner_ids else " "

        print(f"  │  {marker}({seed_num:2d})  {name:<20s} {r64:^6s} {r32:^6s} {s16:^6s} {e8:^6s}  │")

        # Add separator between matchups
        if seed_num in [16, 9, 12, 13, 11, 14, 10]:
            print(f"  │  {'':6s} {'─' * 20} {'─':^6s} {'─':^6s} {'─':^6s} {'─':^6s}  │")

    print(f"  └{'─' * 64}┘")
    print()


def save_bracket_image(results, seeds, champ_probs):
    """Generate a visual bracket PNG."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib.patches import FancyBboxPatch
    except ImportError:
        print("matplotlib not available, skipping image generation")
        return

    fig, ax = plt.subplots(figsize=(20, 14), facecolor='#0d1117')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 70)
    ax.axis('off')
    ax.set_facecolor('#0d1117')

    champ = results['Champion']

    # Title
    ax.text(50, 67, 'MARCH MADNESS 2026', fontsize=28, fontweight='bold',
            ha='center', color='white', fontfamily='sans-serif')
    ax.text(50, 63, 'ML MODEL PREDICTIONS', fontsize=14,
            ha='center', color='#58a6ff', fontfamily='sans-serif')

    # Champion box
    ax.add_patch(FancyBboxPatch((35, 50), 30, 10, boxstyle="round,pad=0.02",
                                 facecolor='#ffd700', alpha=0.2, edgecolor='#ffd700', linewidth=2))
    ax.text(50, 57, '🏆 CHAMPION', fontsize=12, ha='center', color='#ffd700', fontweight='bold')
    ax.text(50, 53, f"({champ['SeedNum']}) {champ['TeamName'].upper()}", fontsize=16,
            ha='center', color='white', fontweight='bold', fontfamily='sans-serif')

    # Final Four
    colors = {'E': '#1f77b4', 'W': '#ff7f0e', 'S': '#2ca02c', 'X': '#d62728'}
    positions = [(15, 38), (85, 38), (15, 18), (85, 18)]

    for i, team in enumerate(results['FinalFour']):
        x, y = positions[i]
        color = colors[team['Region']]

        ax.add_patch(FancyBboxPatch((x-12, y-5), 24, 10, boxstyle="round,pad=0.02",
                                     facecolor=color, alpha=0.3, edgecolor=color, linewidth=2))

        ax.text(x, y+2, REGION_NAMES[team['Region']], fontsize=10,
                ha='center', color=color, fontweight='bold')
        ax.text(x, y-1, f"({team['SeedNum']}) {team['TeamName'][:14]}", fontsize=11,
                ha='center', color='white', fontweight='bold', fontfamily='sans-serif')

    # Connecting lines
    ax.plot([27, 35], [38, 55], color='#30363d', linewidth=2)
    ax.plot([73, 65], [38, 55], color='#30363d', linewidth=2)
    ax.plot([27, 35], [18, 55], color='#30363d', linewidth=2)
    ax.plot([73, 65], [18, 55], color='#30363d', linewidth=2)

    # Championship odds
    if champ_probs is not None:
        merged = champ_probs.merge(seeds[['TeamID', 'SeedNum', 'Region']], on='TeamID', how='left')
        merged = merged.sort_values('ChampionshipProb', ascending=False).head(8)

        ax.text(50, 12, 'CHAMPIONSHIP ODDS', fontsize=11, ha='center', color='#58a6ff', fontweight='bold')

        y_pos = 9
        for _, row in merged.iterrows():
            seed = int(row['SeedNum']) if pd.notna(row.get('SeedNum')) else 0
            name = row.get('TeamName', '?')[:12]
            prob = row.get('ChampionshipProb', 0) * 100
            color = colors.get(row.get('Region', 'E'), '#666')

            # Bar
            bar_width = prob * 0.4
            ax.add_patch(patches.Rectangle((37, y_pos - 0.4), bar_width, 0.8,
                                            facecolor=color, alpha=0.5))

            ax.text(36, y_pos, f"({seed}) {name}", fontsize=8, ha='right',
                    color='white', fontfamily='sans-serif')
            ax.text(37 + bar_width + 1, y_pos, f"{prob:.1f}%", fontsize=8,
                    ha='left', color='white', va='center')
            y_pos -= 1.3

    # Footer
    ax.text(50, 1, 'Generated by ML Ensemble (Logistic Regression + XGBoost + LightGBM) | 10,000 simulations',
            fontsize=8, ha='center', color='#666', fontfamily='sans-serif')

    Path("output").mkdir(exist_ok=True)
    plt.savefig("output/bracket_2026.png", dpi=150, bbox_inches='tight', facecolor='#0d1117')
    print("Saved: output/bracket_2026.png")
    plt.close()


if __name__ == "__main__":
    print("Loading data...")
    seeds, predictions, champ_probs = load_data()

    if len(seeds) == 0:
        print("No 2026 seeds found!")
        exit(1)

    print(f"Found {len(seeds)} teams")
    print("Simulating bracket...")

    results = simulate_bracket(seeds, predictions)

    # Print clean text bracket
    print_bracket(results, seeds, champ_probs)

    # Save to file
    Path("output").mkdir(exist_ok=True)

    # Also save text version
    import sys
    from io import StringIO

    old_stdout = sys.stdout
    sys.stdout = StringIO()
    print_bracket(results, seeds, champ_probs)
    bracket_text = sys.stdout.getvalue()
    sys.stdout = old_stdout

    with open("output/bracket_2026.txt", "w") as f:
        f.write(bracket_text)
    print("\nSaved: output/bracket_2026.txt")

    # Generate image
    save_bracket_image(results, seeds, champ_probs)
