# March Madness 2026: Building a Bracket Predictor

*A development diary documenting the journey from raw data to tournament predictions.*

---

## Project Overview

**Goal:** Build an ML-powered bracket predictor for a 60-person workplace pool.

**Approach:**
- Ensemble of Logistic Regression, XGBoost, and LightGBM
- Leave-One-March-Out cross-validation (17 folds, 2008-2025)
- Monte Carlo simulation for bracket optimization
- Pool differentiation strategy (3-4 strategic upsets)

**Baseline Performance:**
| Model | Brier Score | Accuracy |
|-------|-------------|----------|
| Logistic Regression | 0.198 | 69.4% |
| XGBoost | 0.223 | 67.2% |
| LightGBM | 0.226 | 66.8% |

---

## Day 1: Data Exploration & Massey Features

### The Data Landscape

We're working with two data sources:

**Kaggle Competition Data (35 CSVs):**
- `MRegularSeasonDetailedResults.csv` — 124K regular season box scores
- `MNCAATourneyCompactResults.csv` — 2,585 historical tournament games
- `MMasseyOrdinals.csv` — 5.8M rows (!), 100+ ranking systems per team per day
- `MNCAATourneySeeds.csv` — Tournament seeds since 1985

**External Datasets (38 CSVs from Nishaan Amin):**
- KenPom/Barttorvik advanced metrics (80+ columns)
- 538 Ratings, Heat Check Tournament Index
- Public Picks (ESPN bracket percentages)
- Coach Results, Conference Stats

### Key Finding: The Massey Goldmine

The `MMasseyOrdinals.csv` file is massive — 5.8 million rows. Each row is:
```
Season, RankingDayNum, SystemName, TeamID, OrdinalRank
```

There are **100+ ranking systems** including:
- POM (KenPom)
- SAG (Sagarin)
- MOR (Massey's own)
- DOL (Dolphin)
- RPI, BPI, and many more

**The insight:** Teams where ranking systems *disagree* are interesting. High variance = uncertainty = potential upset.

### Features to Extract

1. **Consensus Rank** — Median across all systems
2. **Rank Volatility** — Standard deviation (high = polarizing)
3. **Best/Worst Spread** — Range between most and least favorable ranking
4. **Top-System Composite** — Average of POM, SAG, MOR, DOL
5. **Late-Season Trajectory** — Rank change from day 100 to 130
6. **Top-25 Agreement** — How many systems have team in top 25?

### Implementation: `src/massey.py`

Created a dedicated module for Massey feature extraction:

```python
from massey import get_all_massey_features, load_massey_ordinals

massey_df = load_massey_ordinals("data/kaggle/MMasseyOrdinals.csv")
features = get_all_massey_features(massey_df)
# Returns: ConsensusRank, RankVolatility, RankSpread, TopSystemComposite,
#          RankTrajectory, AgreementPct, and more
```

---

## Day 2: Optuna Tuning & Pool Strategy

### Hyperparameter Tuning

Created `src/tuning.py` using Optuna for Bayesian optimization:

```python
# Tune XGBoost with 50 trials
from tuning import tune_xgboost
results = tune_xgboost(matchup_df, feature_cols, n_trials=50)
# Returns best params and Brier score
```

**Search space:**
- `n_estimators`: 100-800
- `max_depth`: 2-8
- `learning_rate`: 0.01-0.3 (log scale)
- `subsample`, `colsample_bytree`: 0.5-1.0
- `reg_alpha`, `reg_lambda`: 1e-8 to 10 (log scale)

### Pool Strategy: Finding Contrarian Value

For a 60-person pool, picking all favorites rarely wins. Created `src/pool_strategy.py`:

```python
from pool_strategy import recommend_upsets, print_recommendations

recommendations = recommend_upsets(
    model_probs=predictions,
    public_picks=espn_public_picks,
    seeds=seeds,
    teams=teams,
    season=2025,
    pool_size=60
)
print_recommendations(recommendations)
```

**Key insight:** Look for matchups where:
1. Our model gives underdog 35%+ chance
2. ESPN public picks underdog at <40%
3. The edge × differentiation = contrarian value

---

## Day 3: Lightweight LSTM

### The Challenge

Only ~2,500 tournament games for training. Full LSTM would overfit.

### Solution: Lightweight Architecture

```python
LightweightMatchupLSTM(
    input_dim=8,       # Reduced features: PointDiff, FGPct, FG3Pct, etc.
    hidden_dim=32,     # Half the usual size
    num_layers=1,      # Single layer
    dropout=0.5        # Aggressive regularization
)
```

**Data augmentation:** For each matchup (A vs B, result=1), also create (B vs A, result=0).
This doubles our training data.

**Ensemble weight:** ~10-15% — use as tiebreaker signal, not primary predictor.

---

## Results

### Files Created

| File | Description |
|------|-------------|
| `src/massey.py` | Massey ordinals feature extraction |
| `src/tuning.py` | Optuna hyperparameter optimization |
| `src/pool_strategy.py` | Pool differentiation recommendations |
| `src/lstm_training.py` | Lightweight LSTM for sequences |
| `notebooks/01_eda.ipynb` | Exploratory data analysis |

### Updated Pipeline

```bash
# Basic run
python src/pipeline.py

# With Optuna tuning (slower but better)
python src/pipeline.py --tune --tune-trials 100

# Custom pool size
python src/pipeline.py --pool-size 60
```

### What's Next

1. Run EDA notebook to explore data
2. Test Massey features impact on Brier score
3. Tune with Optuna for final model
4. Generate bracket with pool recommendations

---

## Day 4: Selection Sunday — 2026 Bracket Released

### The Bracket is Set!

Selection Sunday (March 15, 2026) delivered the official NCAA Tournament field. Added all 68 teams to `data/kaggle/MNCAATourneySeeds.csv`.

**No. 1 Seeds:**
| Region | Seed | Team | Notes |
|--------|------|------|-------|
| East (E) | 1 | Duke | #1 overall, Cameron Boozer (22.7 PPG) |
| West (W) | 1 | Arizona | Big 12 champion |
| South (S) | 1 | Florida | Defending national champion |
| Midwest (X) | 1 | Michigan | Opens in Buffalo |

**No. 2 Seeds:** UConn (E), Purdue (W), Houston (S), Iowa State (X)

**No. 3 Seeds:** Michigan State (E), Gonzaga (W), Illinois (S), Virginia (X)

### First Four Games (Dayton)

Four play-in games for the final spots:
- **W11:** Texas vs NC State
- **X11:** Miami (OH) vs SMU
- **X16:** UMBC vs Howard
- **S16:** Prairie View A&M vs Lehigh

### Data Integration

Seeds file updated with region codes (E/W/S/X) and proper TeamID mappings:
```
2026,E01,1181  # Duke
2026,W01,1112  # Arizona
2026,S01,1196  # Florida
2026,X01,1276  # Michigan
...
```

First Four teams use `a`/`b` suffixes (e.g., `X16a` for UMBC, `X16b` for Howard).

### Early Model Insights

Running the pipeline on 2026 data. Key observations from the ensemble:
- Logistic Regression continues to outperform tree models (Brier 0.198 vs 0.22+)
- 115 features now available including 12 Massey-derived metrics
- 2026 regular season has 5,149 games for team statistics

### Sources

- [CBS Sports Selection Sunday](https://www.cbssports.com/college-basketball/news/ncaa-bracket-2026-live-updates-selection-sunday-march-madness-ncaa-tournament/live/)
- [NCAA.com Official Bracket](https://www.ncaa.com/news/basketball-men/mml-official-bracket/2026-03-15/2026-ncaa-tournament-printable-bracket-schedule-march-madness)
- [ESPN 68-Team Breakdown](https://www.espn.com/mens-college-basketball/story/_/id/48156563/march-madness-2026-every-team-mens-ncaa-tournament-bracket-explained)

---

### Bracket Visualization Tools

Created two visualization options:

**1. Python Script** (`src/bracket_viz.py`):
```bash
cd march-madness-2026/march-madness-2026
python src/bracket_viz.py
```
Generates:
- `output/bracket_2026.png` — Full visual bracket
- `output/bracket_2026.txt` — ASCII text bracket

**2. Jupyter Notebook** (`notebooks/02_bracket_2026.ipynb`):
Interactive visualizations including:
- Championship probability bar chart
- Regional bracket diagrams
- Final Four visualization (dark theme)
- Full bracket text output

---

*Next: Run pipeline with 2026 seeds and generate final bracket picks.*
