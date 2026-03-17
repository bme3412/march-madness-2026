# Building a March Madness Bracket Predictor That Explains Itself

*How I used machine learning to predict the 2026 NCAA Tournament—and learned that knowing your model's confidence matters more than the prediction itself.*

---

## The Problem With Bracket Predictions

Every March, 70 million Americans fill out brackets. Most rely on gut feelings, alma mater loyalty, or the dangerous logic of "they're due for an upset." I wanted something more rigorous—a machine learning system that could:

1. **Predict head-to-head matchup probabilities** for any two tournament teams
2. **Simulate thousands of possible tournaments** to find the most likely outcomes
3. **Explain its reasoning** so I'd know when to trust it and when to fade it

That last part turned out to be the most important. A model that says "Duke beats Siena 94%" is useful. A model that says "Duke beats Siena 94%, all three of my sub-models agree, and historically similar matchups went to the favorite 80% of the time" is *actionable*.

---

## The Data: A Goldmine of 5.8 Million Rankings

Kaggle's March Machine Learning Mania competition provides 35 CSV files spanning 40+ years of college basketball. The crown jewel? **MMasseyOrdinals.csv**—5.8 million rows containing daily rankings from 100+ different systems (KenPom, Sagarin, RPI, and dozens more).

```
📂 Stage 1: Loading data...
  ✓ regular_detailed: 124,031 rows
  ✓ tourney_results: 2,585 rows
  ✓ massey: 5,819,228 rows — MMasseyOrdinals.csv
```

I augmented this with 38 external datasets: KenPom efficiency ratings, Barttorvik metrics, 538's Elo system, and ESPN's public pick percentages. The final feature set included **115 columns** per matchup.

### The Insight: Ranking Disagreement = Uncertainty

Here's something I didn't expect: teams where ranking systems *disagree* are the most interesting. If KenPom has a team at #30 but Sagarin has them at #80, that volatility signals something the market hasn't priced in. These are your Cinderella candidates—or your trap games.

I engineered features to capture this:
- **ConsensusRank**: Median across all 100+ systems
- **RankVolatility**: Standard deviation (high = polarizing team)
- **RankTrajectory**: Improvement from mid-season to Selection Sunday

---

## The Models: An Ensemble of Three

I trained three different models and let them vote:

![Model Comparison](output/charts/model_comparison.png)

| Model | Brier Score | Weight |
|-------|-------------|--------|
| Logistic Regression | 0.198 | 35.8% |
| XGBoost | 0.221 | 32.2% |
| LightGBM | 0.223 | 31.9% |

**The surprise: Logistic Regression won.**

The simpler model outperformed the gradient boosted trees. Why? Tournament basketball is inherently noisy. With only ~2,500 historical tournament games to train on, the tree models overfit to patterns that don't generalize. The linear model's inductive bias toward simplicity paid off.

### Leave-One-March-Out Cross-Validation

Standard k-fold CV doesn't work here—you can't train on 2019 games and test on 2018. Tournament basketball has temporal dynamics (rule changes, play style evolution, three-point revolution).

Instead, I used **Leave-One-March-Out (LOMO)** validation:

```python
for test_season in [2008, 2009, ..., 2025]:  # skip 2020
    train = all_games[season != test_season]
    test = all_games[season == test_season]
    model.fit(train)
    evaluate(model, test)
```

![CV Performance by Year](output/charts/lomo_cv_by_year.png)

This gave me 17 realistic "what would have happened" evaluations. The model achieved **70% accuracy** across 1,129 historical tournament games—solid, but not spectacular. More importantly, the Brier score of 0.198 meant the probability estimates were *calibrated*: when the model said 70%, favorites won about 70% of the time.

Notice how 2021 and 2023 were brutal for all models—those were chaotic tournament years with multiple early upsets. The model's worst years align with the tournaments everyone got wrong.

---

## What Drives the Predictions?

Using SHAP (SHapley Additive exPlanations), I decomposed each prediction into feature contributions:

![Feature Importance](output/charts/feature_importance.png)

**SeedDiff dominates.** The difference in tournament seeds is by far the strongest predictor—accounting for more than twice the impact of any other feature. This is both reassuring (the selection committee knows what they're doing) and humbling (sophisticated ML isn't adding *that* much beyond "pick the better seed").

The next tier—NetEffDiff (efficiency margin), offensive ratings, and win percentage—adds incremental value, especially for close matchups.

---

## Historical Upset Rates

Before trusting the model, I wanted to ground-truth it against history. How often do upsets actually happen?

![Upset Rates by Seed](output/charts/upset_by_seed.png)

Key insights:
- **1 vs 16**: Favorites win 99% of the time. (UMBC in 2018 was a once-in-a-generation shock.)
- **5 vs 12**: The famous "upset special"—12-seeds win 35% of the time.
- **8 vs 9**: A true coin flip. These aren't really "upsets."

The model's probabilities closely mirror these historical rates, which is a good sign for calibration.

---

## The Simulation: 10,000 Tournaments

A single bracket pick is fragile. One Cinderella run can blow up the entire prediction. So instead of picking a single bracket, I simulated **10,000 complete tournaments** using the model's matchup probabilities.

Each simulation:
1. Takes the 68-team bracket
2. Plays out each game using the model's P(TeamA beats TeamB)
3. Records who wins the championship

After 10,000 runs, I get championship probabilities that account for the full bracket structure—not just who's "best," but who has the easiest path.

### 2026 Results

![Championship Odds](output/charts/championship_odds.png)

Arizona's the favorite—but with only 28% odds. That's the reality of single-elimination tournaments. The best team doesn't usually win. Over 10,000 simulations, *someone other than Arizona* won 72% of the time.

The top 4 teams (Arizona, Michigan, Duke, Florida) combine for 77% of championship equity. Everyone else is playing for miracles.

---

## The Real Innovation: Explainability

Here's where things get interesting. A prediction without context is just a number. I built an explainability layer that answers three questions for every matchup:

### 1. Do the models agree?

For each game, I track what all three models predict:

```
Alabama (4) vs Furman (15)
  Ensemble:  78.3%
  LogReg:    89.9%   ← Very confident
  XGBoost:   69.3%   ← Less confident
  LightGBM:  74.4%   ← Somewhere in between
  Disagreement: 8.8%
  Conviction: LOW
```

When logistic regression loves a pick but the tree models are skeptical, that's a signal. The 20-point spread between models tells me this isn't a "lock"—something about Furman makes the more complex models nervous.

![Model Agreement](output/charts/model_agreement.png)

The scatter plots show how the three models relate to each other. Most predictions cluster along the diagonal (agreement), but the outliers—where one model diverges—are the games to watch.

I bucket predictions into conviction levels:

![Conviction Distribution](output/charts/conviction_distribution.png)

| Conviction | Criteria |
|------------|----------|
| **LOCK** | <3% disagreement, >85% confidence |
| **HIGH** | <5% disagreement, >75% confidence |
| **MEDIUM** | <8% disagreement |
| **LOW** | <12% disagreement |
| **SPLIT** | >12% disagreement |

Only about 20% of matchups are "LOCK" or "HIGH" conviction. The rest have meaningful uncertainty the models can't resolve.

### 2. What's driving the prediction?

Using SHAP, I decompose each prediction into feature contributions:

```
Top Factors:
  SeedDiff: -11.00 (+0.853)    ← Alabama's better seed adds 85%
  B_Seed: 15.00 (+0.440)       ← Furman being a 15-seed adds 44%
  A_OffEff: 121.30 (+0.396)    ← Alabama's offense adds 40%
```

The seed differential alone accounts for most of the prediction. This is both reassuring (seeds matter) and concerning (we're not adding much beyond chalk).

### 3. What happened historically?

For every 2026 matchup, I find the 5 most similar historical games using KNN on the feature space:

```
Historical Analogues:
  1. 2017: Arizona vs North Dakota — Arizona won (correct)
  2. 2012: Baylor vs Colorado — Baylor won (correct)
  3. 2008: Connecticut vs San Diego — San Diego won (UPSET!)

Analogue accuracy: 100%
Upset rate: 20%
```

This grounds the abstract probability in concrete history. When I see that 1 in 5 similar matchups ended in an upset, that 78% favorite confidence feels appropriately uncertain.

---

## What I Learned

### 1. Simpler models often win in noisy domains

With only 2,585 tournament games to learn from, the logistic regression's bias toward simple decision boundaries outperformed XGBoost's capacity to memorize complex patterns. **More data would change this**—but we don't have more March Madness games.

### 2. Calibration matters more than accuracy

A model that's 70% accurate but says "90% confident" on every pick is useless for decision-making. The Brier score forces honesty: you're penalized for overconfidence, not just wrong answers.

### 3. Model disagreement is information

When my three models disagree significantly, that's not a bug—it's a feature. Those are the games where something unusual is happening in the data. Maybe a mid-major has elite efficiency but a brutal non-conference schedule. Maybe a blue blood had injury issues that don't show up in season averages.

### 4. Historical analogues catch what features miss

No feature set captures everything. But finding similar historical matchups provides a sanity check: "Yes, 4-seeds beat 13-seeds 79% of the time, but *these specific types* of 4-vs-13 matchups have a 30% upset rate."

---

## The Final Bracket

![Path to Championship](output/charts/final_four_path.png)

Based on 10,000 simulations, here's my bracket:

**Final Four:**
- East: Duke (62.8% to reach)
- West: Arizona (68.1% to reach)
- South: Florida (41.6% to reach)
- Midwest: Michigan (56.6% to reach)

**Championship:** Arizona over Duke

**Conviction:** MEDIUM. Arizona's the clear favorite, but Michigan and Duke have realistic paths. The model gives Arizona a 28% championship probability—which means there's a 72% chance I'm wrong.

### Where I'd Deviate From Chalk

For a 60-person office pool, picking all favorites rarely wins. You need differentiation. The model flagged a few spots where the public is undervaluing underdogs:

- **High Point (12)** over Wisconsin (5) — model gives them 52%
- **Santa Clara (10)** over Kentucky (7) — model gives them 48%

These aren't high-conviction picks, but they're spots where the model sees value the crowd doesn't.

---

## Try It Yourself

The full pipeline is available on GitHub. To run:

```bash
git clone <repo>
cd march-madness-2026
pip install -r requirements.txt
python src/pipeline.py --explain
```

Outputs:
- `output/championship_probs.csv` — Championship odds for all 68 teams
- `output/predictions_explained.csv` — Per-matchup probabilities with conviction levels
- `output/explainability.json` — Full feature attribution and historical analogues

The explainability notebook (`notebooks/03_explainability.ipynb`) lets you explore any matchup interactively.

---

## Closing Thought

The dirty secret of March Madness prediction is that **nobody is good at this**. Even the best models top out around 70% accuracy, and single-elimination tournaments amplify randomness.

But that's exactly why explainability matters. I can't tell you who's going to win. What I *can* tell you is:
- How confident the model is
- Whether that confidence is justified by history
- What's driving the prediction

Armed with that context, you can make your own judgment calls. And when your bracket inevitably busts, at least you'll know why.

*Good luck with your brackets.*

---

**Technical Details:**
- Models: Logistic Regression, XGBoost, LightGBM
- Validation: Leave-One-March-Out CV (17 folds, 2008-2025)
- Features: 115 columns including efficiency metrics, Elo ratings, Massey ordinals, momentum
- Simulation: 10,000 Monte Carlo tournament runs
- Explainability: SHAP values, model disagreement, historical KNN analogues

---

*Charts generated with matplotlib/seaborn. Full source code available at `src/generate_blog_charts.py`.*
