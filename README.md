# March Madness 2026 ML Bracket Predictor

ML-powered bracket predictor for the NCAA Men's Basketball Tournament. Ensemble of Logistic Regression, XGBoost, and LightGBM with Leave-One-March-Out cross-validation and Monte Carlo bracket simulation.

## Quick Start

```bash
# 1. Set up environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Download data (set KAGGLE_API_TOKEN or use ~/.kaggle/kaggle.json)
export KAGGLE_API_TOKEN="your_token_here"
kaggle competitions download -c march-machine-learning-mania-2026 -p data/kaggle
unzip data/kaggle/*.zip -d data/kaggle

kaggle datasets download -d nishaanamin/march-madness-data -p data/external
unzip data/external/*.zip -d data/external

# 3. Run the pipeline
python src/pipeline.py
```

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  DATA LAYER                                                  │
│  35 Kaggle CSVs + 38 External Datasets (KenPom, 538, etc.)  │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│  FEATURE ENGINEERING (91 features)                          │
│  • Efficiency metrics (Off/Def per 100 poss)                │
│  • Elo ratings (MOV-adjusted, season regression)            │
│  • Late-season momentum (last 10 games, win streak)         │
│  • Matchup differentials (seed, efficiency, shooting)       │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│  MODEL ENSEMBLE                                              │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐         │
│  │   Logistic   │ │   XGBoost    │ │   LightGBM   │         │
│  │  Brier: .198 │ │  Brier: .223 │ │  Brier: .226 │         │
│  │  Weight: 36% │ │  Weight: 32% │ │  Weight: 32% │         │
│  └──────────────┘ └──────────────┘ └──────────────┘         │
│                         │                                    │
│          Inverse-Brier Weighted → P(TeamA beats TeamB)      │
└─────────────────┬───────────────────────────────────────────┘
                  │
┌─────────────────▼───────────────────────────────────────────┐
│  MONTE CARLO BRACKET SIMULATOR                               │
│  10,000 simulations → Championship & Final Four probs       │
└─────────────────────────────────────────────────────────────┘
```

## Model Performance

Leave-One-March-Out CV (17 folds, 2008-2025 excluding 2020):

| Model | Mean Brier | Accuracy | Ensemble Weight |
|-------|------------|----------|-----------------|
| Logistic Regression | 0.198 | 69.4% | 36.2% |
| XGBoost | 0.223 | 67.2% | 32.1% |
| LightGBM | 0.226 | 66.8% | 31.7% |

## Project Structure

```
march-madness-2026/
├── src/
│   ├── data_loader.py      # Load 35 Kaggle CSVs + external datasets
│   ├── features.py         # Pairwise matchup features & differentials
│   ├── models.py           # LogReg, XGBoost, LightGBM, LSTM, Elo
│   ├── validation.py       # Leave-One-March-Out CV, ensemble optimization
│   ├── bracket_simulator.py # Monte Carlo tournament simulation
│   └── pipeline.py         # End-to-end orchestration
├── data/
│   ├── kaggle/             # Competition CSVs (35 files)
│   ├── external/           # KenPom, Barttorvik, 538, Heat Check (38 files)
│   └── processed/          # Generated features & predictions
├── output/
│   └── championship_probs.csv
├── notebooks/
└── requirements.txt
```

## Pipeline Stages

### Stage 1: Data Loading
- **Kaggle**: Teams, seeds, game results (compact + detailed), Massey ordinals (5.8M rows)
- **External**: KenPom/Barttorvik ratings, 538, Heat Check, conference stats, AP polls

### Stage 2: Feature Engineering
- **Team-season stats**: FG%, 3P%, FT%, rebounds, assists, turnovers, steals, blocks
- **Efficiency**: Offensive/defensive efficiency per 100 possessions (Dean Oliver)
- **Elo ratings**: Margin-of-victory adjusted with 33% season regression
- **Momentum**: Last 10 games win%, point differential, current win streak
- **Differentials**: A-minus-B for all stats between matchup opponents

### Stage 3: Model Training
Three models trained with temporal cross-validation:
```python
# For each tournament year, train on all OTHER years
for test_season in [2008, ..., 2025]:  # skip 2020
    train = data[data["Season"] != test_season]
    test = data[data["Season"] == test_season]
```

### Stage 4: Ensemble
Weights inversely proportional to Brier score (lower = better = more weight).

### Stage 5: Predictions
Generates P(TeamA beats TeamB) for all 2,278 possible tournament matchups.

### Stage 6: Monte Carlo Simulation
10,000 tournament simulations produce:
- Championship probabilities
- Final Four probabilities
- Round-by-round advancement odds

## Output Files

| File | Description |
|------|-------------|
| `output/championship_probs.csv` | Championship & Final Four probs by team |
| `data/processed/predictions_2026.csv` | All pairwise matchup probabilities |
| `data/processed/team_season_stats.csv` | Aggregated team-season statistics |
| `data/processed/matchup_features.csv` | Training features (91 columns) |

## Key Data Files

| File | Rows | Description |
|------|------|-------------|
| `MRegularSeasonDetailedResults.csv` | 124K | Box scores for regular season games |
| `MNCAATourneyCompactResults.csv` | 2.6K | Historical tournament results |
| `MMasseyOrdinals.csv` | 5.8M | 100+ ranking systems per team per day |
| `MNCAATourneySeeds.csv` | 2.6K | Tournament seeds by year |

## Kaggle API Setup

```bash
# Option 1: Environment variable
export KAGGLE_API_TOKEN="KGAT_xxxxx"

# Option 2: Config file
# Download from kaggle.com → Settings → API → Create New Token
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

## Dependencies

```
pandas, numpy, scipy
scikit-learn, xgboost, lightgbm
torch (optional, for LSTM)
kaggle
```

## License

MIT
