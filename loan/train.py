"""Compare models, choose a limit, test on 2025 loans. Run: python -m loan.train"""

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from loan.features import make_features

DATA = "data/loan_applications.csv"
VALID_FROM, TEST_FROM = "2024-07-01", "2025-01-01"
TEAM_SHARE = 0.20  # the team can check one file in five
CHECK_COST, SAVED = 600, 45_000  # rupees, assumed: one manual check, one caught default


def load() -> pd.DataFrame:
    return pd.read_csv(DATA, parse_dates=["disbursed_on"])


def split(loans: pd.DataFrame):
    day = loans["disbursed_on"]
    return (
        loans[day < VALID_FROM],
        loans[(day >= VALID_FROM) & (day < TEST_FROM)],
        loans[day >= TEST_FROM],
    )


def candidates() -> dict:
    return {
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "XGBoost": XGBClassifier(
            n_estimators=250,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            random_state=42,
        ),
    }


def caught(y: pd.Series, risk, share: float = TEAM_SHARE) -> float:
    """Share of all defaults that are in the riskiest part of the list."""
    top = np.argsort(-np.asarray(risk), kind="stable")[: int(len(y) * share)]
    return y.to_numpy()[top].sum() / y.sum()


def scores(y: pd.Series, risk) -> dict:
    return {
        "roc_auc": round(roc_auc_score(y, risk), 3),
        "pr_auc": round(average_precision_score(y, risk), 3),
        "caught_in_top_20%": round(100 * caught(y, risk), 1),
    }


def value(y: pd.Series, flagged) -> int:
    return int((flagged & (y == 1)).sum() * SAVED - flagged.sum() * CHECK_COST)


def style(ax, title):
    ax.set_title(title, loc="left", weight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeeee")
    ax.set_axisbelow(True)


def draw(y: pd.Series, risk: pd.Series, limit: float) -> pd.DataFrame:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    order = y.loc[risk.sort_values(ascending=False).index]
    x = np.arange(1, len(order) + 1) / len(order) * 100
    a.plot(x, order.cumsum() / order.sum() * 100, color="#257de0", linewidth=2.4, label="Model")
    a.plot([0, 100], [0, 100], color="#9aa1b0", linestyle="--", label="Random checks")
    a.axvline((risk >= limit).mean() * 100, color="#f47230", label="Files sent to the team")
    a.set(xlabel="Files checked, riskiest first (%)", ylabel="Defaults found (%)")
    a.legend(frameon=False, loc="lower right")
    style(a, "Defaults found by checking files")

    group = pd.qcut(risk, 5, labels=["Lowest", "Low", "Middle", "High", "Highest"])
    cal = pd.DataFrame(
        {
            "predicted": risk.groupby(group, observed=True).mean() * 100,
            "real": y.groupby(group, observed=True).mean() * 100,
        }
    )
    pos = np.arange(5)
    b.bar(pos - 0.2, cal["predicted"], 0.4, color="#257de0", label="Predicted")
    b.bar(pos + 0.2, cal["real"], 0.4, color="#f2a600", label="Real")
    b.set_xticks(pos, cal.index)
    b.set(xlabel="Risk group", ylabel="Default rate (%)")
    b.legend(frameon=False)
    style(b, "Predicted and real default rate")
    fig.tight_layout()
    fig.savefig("images/results.png", dpi=150)
    return cal.round(1)


def main():
    loans = load()
    train, valid, test = split(loans)
    print(f"train {len(train):,}  validation {len(valid):,}  test {len(test):,} loans")
    print(f"default rate in the test period: {test['defaulted'].mean():.1%}\n")

    models, results = candidates(), {}
    for name, m in models.items():
        m.fit(make_features(train), train["defaulted"])
        results[name] = scores(valid["defaulted"], m.predict_proba(make_features(valid))[:, 1])
    table = pd.DataFrame(results).T
    print("Validation, used to choose the model\n" + table.to_string(), "\n")
    best = table["roc_auc"].idxmax()
    model = models[best]
    limit = float(np.quantile(model.predict_proba(make_features(valid))[:, 1], 1 - TEAM_SHARE))

    y = test["defaulted"]
    final = {n: scores(y, m.predict_proba(make_features(test))[:, 1]) for n, m in models.items()}
    final["Credit score only"] = scores(
        y, -test["credit_score"].fillna(train["credit_score"].median())
    )
    print("Test, 2025 loans\n" + pd.DataFrame(final).T.to_string(), "\n")

    risk = pd.Series(model.predict_proba(make_features(test))[:, 1], index=test.index)
    flagged = risk >= limit
    print(f"Chosen: {best}. A person checks files with a risk of {limit:.1%} or more")
    print(f"Test: {flagged.mean():.1%} of files checked, {y[flagged].sum()} of {y.sum()} defaults")
    print(f"Value with the assumed costs: ₹{value(y, flagged) / 1e5:.1f} lakh\n")

    Path("images").mkdir(exist_ok=True)
    print(draw(y, risk, limit).to_string(), "\n")
    by_job = pd.DataFrame(
        {
            "loans": test.groupby("employment").size(),
            "checked_%": flagged.groupby(test["employment"]).mean() * 100,
            "real_default_%": y.groupby(test["employment"]).mean() * 100,
        }
    )
    print(by_job.round(1).to_string())

    Path("model").mkdir(exist_ok=True)
    joblib.dump({"name": best, "model": model, "limit": limit}, "model/loan.joblib")


if __name__ == "__main__":
    main()
