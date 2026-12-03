# Airbnb New User Bookings (CSCE 41403, Group G10)

Our data analysis project for CSCE 41403 Data Mining at the University of Arkansas (Fall 2026), by Carlos Zamora, Daniel Martinez and Josh Godoy.

**Question:** when a new user signs up, will they book a trip, and if so, in which country?

**Data:** the Kaggle competition [Airbnb New User Bookings](https://www.kaggle.com/c/airbnb-recruiting-new-user-bookings): 213,451 labeled users, 62,096 test users and about 10.6 million website clicks.

## Results

| | NDCG@5 |
|---|---|
| Our validation set (train on users who signed up before April 2014, test on April to June 2014): always guess the 5 most common answers | 0.822 |
| Our validation set: gradient boosted trees (best of our 7 models) | 0.853 |
| Kaggle public score (late submission of `out/submission.csv`) | 0.88001 |
| Kaggle private score (same submission) | 0.88497 |

The private score would place about 150th of the 1,459 teams on the final leaderboard. Almost all of the gain over the baseline comes from predicting *who will not book*. For people who do book, our model picks the right country about as often as simply guessing the United States.

## How to run

1. Download `train_users_2.csv`, `test_users.csv` and `sessions.csv` from the competition's data page and unzip them into `data/`.
2. `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`
3. `./run_all.sh` (about 4 minutes)

## What each script does

| Script | What it does | Course topic |
|---|---|---|
| `src/01_profile.py` | Looks at the data and finds its problems (a leaked column, messy ages, missing click logs) | Data preprocessing |
| `src/02_features.py` | Builds one row per user: profile and signup columns plus click counts (208 features) | One-hot encoding, aggregation |
| `src/03_patterns.py` | Association rules scored by lift, k-means user groups, PCA picture | Ch. 6, Ch. 10, Ch. 3 |
| `src/04_models.py` | Baseline and six classifiers, the two-step model, the Kaggle submission file | Ch. 8, Ch. 9, logistic regression |
| `src/common.py` | Shared helpers and the NDCG@5 metric | |

Outputs: charts in `out/figs/`, tables in `out/tables/`, every number in `out/facts.json`, and the Kaggle file in `out/submission.csv`.
