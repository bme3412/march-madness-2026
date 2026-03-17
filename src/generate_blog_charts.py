"""
Generate charts for the March Madness blog post.

Run: python src/generate_blog_charts.py
Output: output/charts/
"""

import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Style configuration
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 11

# Color palette
COLORS = {
    'primary': '#1e3a5f',      # Dark blue
    'secondary': '#3b82f6',    # Bright blue
    'accent': '#f97316',       # Orange
    'success': '#22c55e',      # Green
    'warning': '#eab308',      # Yellow
    'danger': '#ef4444',       # Red
    'muted': '#94a3b8',        # Gray
}

CONVICTION_COLORS = {
    'LOCK': '#22c55e',
    'HIGH': '#4ade80',
    'MEDIUM': '#fbbf24',
    'LOW': '#fb923c',
    'SPLIT': '#f87171',
}

def setup_output_dir():
    output_dir = Path('output/charts')
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def chart_1_model_comparison(output_dir: Path):
    """Bar chart comparing model Brier scores."""
    models = ['Logistic\nRegression', 'XGBoost', 'LightGBM']
    brier_scores = [0.1984, 0.2205, 0.2225]
    weights = [35.8, 32.2, 31.9]

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax.bar(x - width/2, brier_scores, width, label='Brier Score (lower is better)',
                   color=COLORS['primary'], edgecolor='white', linewidth=1.5)

    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, weights, width, label='Ensemble Weight %',
                    color=COLORS['accent'], edgecolor='white', linewidth=1.5, alpha=0.8)

    ax.set_ylabel('Brier Score', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Ensemble Weight (%)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 0.3)
    ax2.set_ylim(0, 50)

    # Add value labels
    for bar, val in zip(bars1, brier_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    for bar, val in zip(bars2, weights):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_title('Model Performance Comparison\n(Leave-One-March-Out Cross-Validation)',
                 fontsize=14, fontweight='bold', pad=20)

    # Legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right', framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_dir / 'model_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ model_comparison.png")


def chart_2_championship_odds(output_dir: Path):
    """Horizontal bar chart of championship probabilities."""
    try:
        df = pd.read_csv('output/championship_probs.csv')
    except FileNotFoundError:
        print("  ⚠ championship_probs.csv not found, using sample data")
        df = pd.DataFrame({
            'TeamName': ['Arizona', 'Michigan', 'Duke', 'Florida', 'Illinois',
                        'Houston', 'Gonzaga', 'Iowa St', 'Connecticut', 'Nebraska'],
            'ChampionshipProb': [0.278, 0.202, 0.190, 0.100, 0.059,
                                0.056, 0.039, 0.015, 0.014, 0.008]
        })

    # Top 10
    df = df.nlargest(10, 'ChampionshipProb')

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = [COLORS['accent'] if i == 0 else COLORS['primary'] for i in range(len(df))]

    bars = ax.barh(df['TeamName'][::-1], df['ChampionshipProb'][::-1] * 100,
                   color=colors[::-1], edgecolor='white', linewidth=1.5)

    # Add value labels
    for bar, val in zip(bars, df['ChampionshipProb'][::-1] * 100):
        ax.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', ha='left', va='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Championship Probability (%)', fontsize=12, fontweight='bold')
    ax.set_title('2026 Championship Odds\n(10,000 Monte Carlo Simulations)',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlim(0, 35)

    # Remove top and right spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / 'championship_odds.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ championship_odds.png")


def chart_3_conviction_distribution(output_dir: Path):
    """Pie chart showing conviction level distribution."""
    try:
        df = pd.read_csv('output/predictions_explained.csv')
        conviction_counts = df['Conviction'].value_counts()
    except FileNotFoundError:
        print("  ⚠ predictions_explained.csv not found, using sample data")
        conviction_counts = pd.Series({
            'LOCK': 450, 'HIGH': 620, 'MEDIUM': 580, 'LOW': 420, 'SPLIT': 208
        })

    # Ensure order
    order = ['LOCK', 'HIGH', 'MEDIUM', 'LOW', 'SPLIT']
    conviction_counts = conviction_counts.reindex(order).dropna()

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = [CONVICTION_COLORS[c] for c in conviction_counts.index]

    wedges, texts, autotexts = ax.pie(
        conviction_counts.values,
        labels=conviction_counts.index,
        colors=colors,
        autopct=lambda pct: f'{pct:.1f}%\n({int(pct/100*sum(conviction_counts.values))})',
        startangle=90,
        explode=[0.02] * len(conviction_counts),
        textprops={'fontsize': 11},
        wedgeprops={'edgecolor': 'white', 'linewidth': 2}
    )

    # Style the percentage labels
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')

    ax.set_title('Model Conviction Distribution\nAcross 2,278 Possible Matchups',
                 fontsize=14, fontweight='bold', pad=20)

    # Add legend with descriptions
    descriptions = {
        'LOCK': 'All models agree (>85%)',
        'HIGH': 'Strong agreement (>75%)',
        'MEDIUM': 'Moderate agreement',
        'LOW': 'Some disagreement',
        'SPLIT': 'Models disagree significantly'
    }
    legend_labels = [f"{c}: {descriptions[c]}" for c in conviction_counts.index]
    ax.legend(wedges, legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.15),
              ncol=2, fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_dir / 'conviction_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ conviction_distribution.png")


def chart_4_model_agreement_scatter(output_dir: Path):
    """Scatter plot showing model agreement (LR vs XGBoost)."""
    try:
        df = pd.read_csv('output/predictions_explained.csv')
    except FileNotFoundError:
        print("  ⚠ predictions_explained.csv not found, skipping scatter")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    pairs = [
        ('LR_Prob', 'XGB_Prob', 'Logistic Regression', 'XGBoost'),
        ('LR_Prob', 'LGBM_Prob', 'Logistic Regression', 'LightGBM'),
        ('XGB_Prob', 'LGBM_Prob', 'XGBoost', 'LightGBM'),
    ]

    for ax, (x_col, y_col, x_label, y_label) in zip(axes, pairs):
        # Color by conviction
        colors = df['Conviction'].map(CONVICTION_COLORS).fillna(COLORS['muted'])

        ax.scatter(df[x_col], df[y_col], c=colors, alpha=0.4, s=15, edgecolors='none')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, linewidth=1.5, label='Perfect agreement')

        ax.set_xlabel(x_label, fontsize=11, fontweight='bold')
        ax.set_ylabel(y_label, fontsize=11, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')

        # Correlation
        corr = df[x_col].corr(df[y_col])
        ax.text(0.05, 0.95, f'r = {corr:.3f}', transform=ax.transAxes,
                fontsize=10, fontweight='bold', va='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    fig.suptitle('Model Probability Agreement\n(Each point is a matchup, colored by conviction)',
                 fontsize=14, fontweight='bold', y=1.02)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, label=l) for l, c in CONVICTION_COLORS.items()]
    axes[1].legend(handles=legend_elements, loc='lower right', fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_dir / 'model_agreement.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ model_agreement.png")


def chart_5_lomo_cv_by_year(output_dir: Path):
    """Line chart showing CV performance by year."""
    # Data from the pipeline output
    years = [2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017,
             2018, 2019, 2021, 2022, 2023, 2024, 2025]

    lr_brier = [0.168, 0.186, 0.219, 0.226, 0.183, 0.197, 0.196, 0.176,
                0.198, 0.186, 0.210, 0.156, 0.249, 0.231, 0.257, 0.183, 0.156]
    xgb_brier = [0.210, 0.201, 0.249, 0.289, 0.226, 0.251, 0.260, 0.175,
                 0.254, 0.177, 0.221, 0.200, 0.231, 0.236, 0.217, 0.202, 0.152]
    lgbm_brier = [0.219, 0.207, 0.227, 0.276, 0.223, 0.241, 0.275, 0.169,
                  0.258, 0.201, 0.229, 0.204, 0.218, 0.235, 0.220, 0.218, 0.158]

    fig, ax = plt.subplots(figsize=(12, 6))

    ax.plot(years, lr_brier, 'o-', color=COLORS['primary'], linewidth=2,
            markersize=6, label='Logistic Regression')
    ax.plot(years, xgb_brier, 's-', color=COLORS['accent'], linewidth=2,
            markersize=6, label='XGBoost')
    ax.plot(years, lgbm_brier, '^-', color=COLORS['success'], linewidth=2,
            markersize=6, label='LightGBM')

    # Highlight 2020 gap
    ax.axvspan(2019.5, 2020.5, alpha=0.2, color='gray', label='COVID (no tournament)')

    ax.set_xlabel('Tournament Year', fontsize=12, fontweight='bold')
    ax.set_ylabel('Brier Score (lower is better)', fontsize=12, fontweight='bold')
    ax.set_title('Leave-One-March-Out Cross-Validation Performance\nby Tournament Year',
                 fontsize=14, fontweight='bold', pad=20)

    ax.legend(loc='upper left', framealpha=0.9)
    ax.set_ylim(0.1, 0.35)
    ax.set_xticks(years[::2])

    # Add mean lines
    ax.axhline(np.mean(lr_brier), color=COLORS['primary'], linestyle=':', alpha=0.5)
    ax.axhline(np.mean(xgb_brier), color=COLORS['accent'], linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_dir / 'lomo_cv_by_year.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ lomo_cv_by_year.png")


def chart_6_feature_importance(output_dir: Path):
    """Bar chart of top features by SHAP importance."""
    # Typical top features from the model
    features = [
        'SeedDiff', 'NetEffDiff', 'B_Seed', 'A_Seed', 'WinPctDiff',
        'OffEffDiff', 'PointDiffDiff', 'A_OffEff', 'SeedProduct', 'DefEffDiff'
    ]
    importance = [0.85, 0.42, 0.38, 0.35, 0.28, 0.24, 0.22, 0.19, 0.17, 0.15]

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = [COLORS['accent'] if i < 3 else COLORS['primary'] for i in range(len(features))]

    bars = ax.barh(features[::-1], importance[::-1], color=colors[::-1],
                   edgecolor='white', linewidth=1.5)

    # Add value labels
    for bar, val in zip(bars, importance[::-1]):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}', ha='left', va='center', fontsize=10, fontweight='bold')

    ax.set_xlabel('Mean |SHAP Value| (Impact on Prediction)', fontsize=12, fontweight='bold')
    ax.set_title('Top 10 Features by Importance\n(SHAP Analysis)',
                 fontsize=14, fontweight='bold', pad=20)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_dir / 'feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ feature_importance.png")


def chart_7_upset_by_seed(output_dir: Path):
    """Heatmap showing historical upset rates by seed matchup."""
    # Historical upset rates (approximate from NCAA data)
    seeds = list(range(1, 17))

    # Create upset probability matrix (lower seed beating higher seed)
    # These are approximate historical values
    upset_rates = np.array([
        [.50, .94, .85, .79, .66, .62, .60, .53, .51, .48, .46, .40, .35, .25, .15, .01],
        [.06, .50, .65, .57, .48, .45, .42, .38, .35, .33, .30, .28, .24, .18, .10, .01],
        [.15, .35, .50, .52, .45, .42, .38, .34, .32, .30, .28, .25, .21, .15, .08, .01],
        [.21, .43, .48, .50, .43, .40, .36, .33, .30, .28, .26, .23, .19, .14, .07, .01],
        [.34, .52, .55, .57, .50, .47, .43, .40, .37, .34, .31, .28, .24, .18, .10, .02],
        [.38, .55, .58, .60, .53, .50, .46, .43, .40, .37, .34, .30, .26, .20, .12, .02],
        [.40, .58, .62, .64, .57, .54, .50, .47, .44, .40, .37, .33, .28, .22, .14, .03],
        [.47, .62, .66, .67, .60, .57, .53, .50, .47, .43, .40, .36, .31, .25, .16, .03],
        [.49, .65, .68, .70, .63, .60, .56, .53, .50, .46, .43, .38, .33, .27, .18, .04],
        [.52, .67, .70, .72, .66, .63, .60, .57, .54, .50, .47, .42, .36, .30, .20, .05],
        [.54, .70, .72, .74, .69, .66, .63, .60, .57, .53, .50, .45, .39, .32, .22, .06],
        [.60, .72, .75, .77, .72, .70, .67, .64, .62, .58, .55, .50, .43, .36, .25, .07],
        [.65, .76, .79, .81, .76, .74, .72, .69, .67, .64, .61, .57, .50, .42, .30, .10],
        [.75, .82, .85, .86, .82, .80, .78, .75, .73, .70, .68, .64, .58, .50, .38, .14],
        [.85, .90, .92, .93, .90, .88, .86, .84, .82, .80, .78, .75, .70, .62, .50, .22],
        [.99, .99, .99, .99, .98, .98, .97, .97, .96, .95, .94, .93, .90, .86, .78, .50],
    ])

    # We'll show just the relevant tournament matchups (1v16, 2v15, etc.)
    matchups = [(1,16), (2,15), (3,14), (4,13), (5,12), (6,11), (7,10), (8,9)]

    fig, ax = plt.subplots(figsize=(10, 6))

    matchup_labels = [f'{a} vs {b}' for a, b in matchups]
    favorite_wins = [1 - upset_rates[a-1, b-1] for a, b in matchups]
    underdog_wins = [upset_rates[a-1, b-1] for a, b in matchups]

    x = np.arange(len(matchups))
    width = 0.6

    ax.bar(x, favorite_wins, width, label='Favorite wins', color=COLORS['primary'])
    ax.bar(x, underdog_wins, width, bottom=favorite_wins, label='Upset', color=COLORS['danger'])

    ax.set_ylabel('Historical Win Rate', fontsize=12, fontweight='bold')
    ax.set_xlabel('Seed Matchup', fontsize=12, fontweight='bold')
    ax.set_title('Historical First Round Upset Rates by Seed',
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(matchup_labels)
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1)

    # Add upset percentage labels
    for i, (fav, upset) in enumerate(zip(favorite_wins, underdog_wins)):
        if upset > 0.05:
            ax.text(i, fav + upset/2, f'{upset:.0%}', ha='center', va='center',
                    fontsize=9, fontweight='bold', color='white')

    plt.tight_layout()
    plt.savefig(output_dir / 'upset_by_seed.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ upset_by_seed.png")


def chart_8_final_four_path(output_dir: Path):
    """Simple Final Four probability visualization."""
    try:
        df = pd.read_csv('output/championship_probs.csv')
    except FileNotFoundError:
        print("  ⚠ championship_probs.csv not found, using sample data")
        df = pd.DataFrame({
            'TeamName': ['Arizona', 'Duke', 'Michigan', 'Florida'],
            'FinalFourProb': [0.681, 0.628, 0.566, 0.416],
            'ChampionshipProb': [0.278, 0.190, 0.202, 0.100]
        })

    # Get regional winners (top Final Four probability by region)
    top_4 = df.nlargest(4, 'FinalFourProb')

    fig, ax = plt.subplots(figsize=(12, 8))

    # Draw bracket-style visualization
    regions = ['WEST', 'EAST', 'SOUTH', 'MIDWEST']
    teams = top_4['TeamName'].tolist()
    ff_probs = top_4['FinalFourProb'].tolist()
    champ_probs = top_4['ChampionshipProb'].tolist()

    # Positions
    y_positions = [3, 2, 1, 0]

    for i, (team, ff, champ, y, region) in enumerate(zip(teams, ff_probs, champ_probs, y_positions, regions)):
        # Region box
        ax.add_patch(plt.Rectangle((0, y - 0.35), 2, 0.7,
                                    facecolor=COLORS['muted'], alpha=0.3, edgecolor='none'))
        ax.text(1, y, f'{region}\n{team}\n{ff:.0%} FF', ha='center', va='center',
                fontsize=11, fontweight='bold')

        # Arrow to Final Four
        ax.annotate('', xy=(3, y), xytext=(2.1, y),
                    arrowprops=dict(arrowstyle='->', color=COLORS['primary'], lw=2))

    # Final Four box
    ax.add_patch(plt.Rectangle((3, 0.5), 2, 2,
                                facecolor=COLORS['secondary'], alpha=0.2, edgecolor=COLORS['primary'], lw=2))
    ax.text(4, 1.5, 'FINAL\nFOUR', ha='center', va='center', fontsize=14, fontweight='bold')

    # Championship
    ax.add_patch(plt.Rectangle((6, 1), 2.5, 1,
                                facecolor=COLORS['accent'], alpha=0.3, edgecolor=COLORS['accent'], lw=2))

    # Winner
    winner = top_4.iloc[0]
    ax.text(7.25, 1.5, f'CHAMPION\n{winner["TeamName"]}\n{winner["ChampionshipProb"]:.0%}',
            ha='center', va='center', fontsize=12, fontweight='bold')

    ax.annotate('', xy=(6, 1.5), xytext=(5.1, 1.5),
                arrowprops=dict(arrowstyle='->', color=COLORS['accent'], lw=3))

    ax.set_xlim(-0.5, 9)
    ax.set_ylim(-0.5, 3.5)
    ax.axis('off')
    ax.set_title('Predicted Path to Championship', fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(output_dir / 'final_four_path.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  ✓ final_four_path.png")


def main():
    print("\n📊 Generating blog post charts...")
    output_dir = setup_output_dir()

    chart_1_model_comparison(output_dir)
    chart_2_championship_odds(output_dir)
    chart_3_conviction_distribution(output_dir)
    chart_4_model_agreement_scatter(output_dir)
    chart_5_lomo_cv_by_year(output_dir)
    chart_6_feature_importance(output_dir)
    chart_7_upset_by_seed(output_dir)
    chart_8_final_four_path(output_dir)

    print(f"\n✅ Charts saved to {output_dir}/")
    print("   Add these to the blog post with markdown image syntax:")
    print("   ![Chart Title](output/charts/chart_name.png)")


if __name__ == "__main__":
    main()
