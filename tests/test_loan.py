import joblib
import pandas as pd
import pytest

from loan.explain import explain
from loan.features import LEAKS, make_features
from loan.train import caught, load, split, value


@pytest.fixture(scope="module")
def loans():
    return load()


@pytest.fixture(scope="module")
def bundle():
    return joblib.load("model/loan.joblib")


def test_emi_formula():
    loan = pd.DataFrame(
        [
            {
                "interest_rate": 12.0,
                "loan_amount": 100_000,
                "tenure_months": 12,
                "existing_emi": 0,
                "monthly_income": 10_000,
                "credit_score": None,
                "late_payments_2y": 0,
                "age": 30,
                "employment": "Salaried",
                "purpose": "Medical",
            }
        ]
    )
    x = make_features(loan).iloc[0]
    assert x["foir"] == pytest.approx(0.8885, abs=1e-4)  # an EMI of ₹8,885
    assert x["new_to_credit"] == 1


def test_leaking_columns_are_not_used(loans):
    changed = loans.assign(**{c: 99 for c in LEAKS}, defaulted=1)
    pd.testing.assert_frame_equal(make_features(loans), make_features(changed))


def test_split_goes_forward_in_time(loans):
    train, valid, test = split(loans)
    assert train["disbursed_on"].max() < valid["disbursed_on"].min()
    assert valid["disbursed_on"].max() < test["disbursed_on"].min()
    assert len(train) + len(valid) + len(test) == len(loans)


def test_business_numbers():
    y = pd.Series([1, 0, 0, 0, 1])
    assert caught(y, [0.9, 0.1, 0.2, 0.3, 0.4], share=0.2) == 0.5
    assert value(y, pd.Series([True, True, False, False, False])) == 45_000 - 2 * 600


def test_late_payments_raise_the_risk(loans, bundle):
    loan = loans.iloc[[0]]
    good = explain(bundle, loan.assign(late_payments_2y=0))
    bad = explain(bundle, loan.assign(late_payments_2y=6))
    assert bad["risk"] > good["risk"]
    assert "late payments in the last two years" in bad["raises"]


def test_reasons_describe_the_customer(loans, bundle):
    r = explain(bundle, loans[loans["employment"] == "Salaried"].iloc[[0]])
    assert not {"gig worker", "self-employed"} & set(r["raises"] + r["lowers"])
