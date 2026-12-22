import pytest

from src.data import add_features, load_data

FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
OSF_THRESHOLDS = {"L": 11000, "M": 12000, "H": 13000}

RULES = {
    "HDF": lambda d: (d["temp_diff"] < 8.6) & (d["rpm"] < 1380),
    "PWF": lambda d: (d["power_w"] < 3500) | (d["power_w"] > 9000),
    "OSF": lambda d: d["wear_torque"] > d["type"].map(OSF_THRESHOLDS),
}


@pytest.fixture(scope="module")
def df():
    return add_features(load_data())


def test_row_count(df):
    assert len(df) == 10000


def test_no_nulls_or_duplicates(df):
    assert df.isna().sum().sum() == 0
    assert df.duplicated().sum() == 0


def test_flags_are_binary(df):
    for col in ["failure", *FLAGS]:
        assert set(df[col].unique()) <= {0, 1}, col


def test_failure_count(df):
    assert df["failure"].sum() == 339


@pytest.mark.parametrize("mode", list(RULES))
def test_rule_matches_flag(df, mode):
    mismatches = (RULES[mode](df) != df[mode].astype(bool)).sum()
    assert mismatches == 0, f"{mode}: {mismatches} rows disagree with the documented rule"


def test_main_modes_imply_failure(df):
    flagged = df[["TWF", "HDF", "PWF", "OSF"]].sum(axis=1) > 0
    assert (df.loc[flagged, "failure"] == 1).all()


def test_known_rnf_inconsistency(df):
    # Documented quirk: 18 rows flag a random failure but are labeled as non-failure.
    assert ((df["RNF"] == 1) & (df["failure"] == 0)).sum() == 18