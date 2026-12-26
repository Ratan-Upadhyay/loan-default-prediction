# Loan Default Prediction

![CI](https://github.com/Ratan-Upadhyay/loan-default-prediction/actions/workflows/ci.yml/badge.svg)

A small lender can check one loan file in five by hand. This project ranks the files by risk, so that the team checks the right ones, and gives the reasons for every decision. The model never rejects anyone alone.

> The 8,000 loans are made up for learning.

## Results

The models were trained on loans up to June 2024 and chosen on the second half of 2024. The test uses 1,566 loans from 2025, of which 124 defaulted.

| Model | ROC AUC | PR AUC | Defaults in the riskiest 20% |
|---|---|---|---|
| Credit score only | 0.721 | 0.210 | 50.0% |
| XGBoost | 0.788 | 0.243 | 58.1% |
| **Logistic regression** | **0.814** | **0.279** | **60.5%** |

The simpler model won, so it is the one in use. With the limit from 2024, the team checks 20.8% of the 2025 files and finds 76 of the 124 defaults.

![Defaults found, and predicted against real default rate](images/results.png)

## What to look at

- **A leaking column.** `collection_calls` predicts defaults almost perfectly, but the calls happen after a customer stops paying. The model never sees it, and a test keeps it that way.
- **Split by time.** The model learns from the past and is tested on the future, as in a real bank.
- **Honest probabilities.** The right chart compares predicted and real default rates per risk group.
- **Reasons for each decision.**

```text
$ python -m loan.explain L07694
Risk of default: 87.2%
Decision: a person checks this file
Raises the risk: a large share of income goes into EMIs, low credit score, loan for a business
Lowers the risk: few or no late payments, not a gig worker, small loan compared with income
```

## Fairness

| Employment | Files checked | Real default rate |
|---|---|---|
| Salaried | 16.2% | 7.4% |
| Self-employed | 24.1% | 8.0% |
| Gig worker | 38.7% | 10.5% |

Gig workers are checked more than twice as often as salaried people, while their default rate is only 1.4 times as high. A lender must look at this gap before using the model. The model also uses age, which needs a legal check.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m loan.train
python -m loan.explain L07694
```

To run the tests: `pip install -r requirements-dev.txt && python -m pytest`

The rupee value that the training prints uses two assumptions: a check costs ₹600 and a caught default saves ₹45,000.
