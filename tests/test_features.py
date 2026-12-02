import pandas as pd
from src.features import make_is_late


def test_make_is_late():
    actual = pd.Series(pd.to_datetime([
        "2020-01-09",  # Arrived before promised date
        "2020-01-10",  # Arrived on promised date
        "2020-01-11"   # Arrived after promised date
    ]))

    promised = pd.Series(pd.to_datetime([
        "2020-01-10",
        "2020-01-10",
        "2020-01-10"
    ]))

    result = make_is_late(actual, promised)

    assert result.tolist() == [0, 0, 1]