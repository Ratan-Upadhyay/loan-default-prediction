"""Turn a loan application into features that a banker understands."""

import pandas as pd

# collection_calls is in the file, but the calls happen after a customer stops paying.
# Nobody knows this number on the day of the application, so the model must never see it.
LEAKS = ["collection_calls"]


def make_features(d: pd.DataFrame) -> pd.DataFrame:
    r = d["interest_rate"] / 1200  # monthly rate
    emi = d["loan_amount"] * r / (1 - (1 + r) ** -d["tenure_months"])
    return pd.DataFrame(
        {
            "foir": (emi + d["existing_emi"]) / d["monthly_income"],
            "loan_to_income": d["loan_amount"] / (12 * d["monthly_income"]),
            "credit_score": d["credit_score"].astype("float64"),
            "new_to_credit": d["credit_score"].isna().astype(int),
            "late_payments_2y": d["late_payments_2y"],
            "age": d["age"],
            "tenure_months": d["tenure_months"],
            "self_employed": (d["employment"] == "Self-employed").astype(int),
            "gig_worker": (d["employment"] == "Gig worker").astype(int),
            "for_business": (d["purpose"] == "Business").astype(int),
        }
    )
