"""Explain one decision. Run: python -m loan.explain L00123"""

import sys

import joblib
import pandas as pd
import xgboost as xgb

from loan.features import make_features
from loan.train import load

# How a feature reads when it raises the risk, and when it lowers it
TEXT = {
    "foir": ("a large share of income goes into EMIs", "a small share of income goes into EMIs"),
    "loan_to_income": ("large loan compared with income", "small loan compared with income"),
    "credit_score": ("low credit score", "good credit score"),
    "late_payments_2y": ("late payments in the last two years", "few or no late payments"),
    "age": ("age", "age"),
    "tenure_months": ("length of the loan", "length of the loan"),
}
YES_NO = {
    "new_to_credit": ("no credit history", "has a credit history"),
    "self_employed": ("self-employed", "not self-employed"),
    "gig_worker": ("gig worker", "not a gig worker"),
    "for_business": ("loan for a business", "loan is not for a business"),
}


def describe(feature: str, value: float, raises: bool) -> str:
    if feature in YES_NO:
        return YES_NO[feature][0 if value == 1 else 1]
    return TEXT[feature][0 if raises else 1]


def contributions(model, x: pd.DataFrame) -> pd.Series:
    """How much each feature moves the risk of one customer, in log-odds."""
    if isinstance(model, xgb.XGBClassifier):
        parts = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0][:-1]
    else:  # logistic regression: scaled value times weight
        parts = model[:-1].transform(x)[0] * model[-1].coef_[0]
    return pd.Series(parts, index=x.columns)


def explain(bundle: dict, loan: pd.DataFrame) -> dict:
    x = make_features(loan)
    risk = float(bundle["model"].predict_proba(x)[0, 1])
    parts = contributions(bundle["model"], x)
    return {
        "risk": risk,
        "check": risk >= bundle["limit"],
        "raises": [describe(f, x[f].iloc[0], True) for f in parts[parts > 0.05].nlargest(3).index],
        "lowers": [
            describe(f, x[f].iloc[0], False) for f in parts[parts < -0.05].nsmallest(3).index
        ],
    }


def main():
    if len(sys.argv) != 2:
        sys.exit("Use: python -m loan.explain LOAN_ID")
    loans = load()
    loan = loans[loans["loan_id"] == sys.argv[1]]
    if loan.empty:
        sys.exit(f"No loan {sys.argv[1]}. Example: {loans['loan_id'].iloc[0]}")
    r = explain(joblib.load("model/loan.joblib"), loan)
    print(f"Risk of default: {r['risk']:.1%}")
    print("Decision:", "a person checks this file" if r["check"] else "normal process")
    print("Raises the risk:", ", ".join(r["raises"]) or "nothing important")
    print("Lowers the risk:", ", ".join(r["lowers"]) or "nothing important")


if __name__ == "__main__":
    main()
