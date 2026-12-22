from src.data import ENG, LEAKAGE, add_features, load_data, split_data


def test_no_leakage_columns_in_features():
    assert not set(LEAKAGE) & set(ENG)
    assert not {"failure", "UDI", "Product ID"} & set(ENG)


def test_split_is_stratified_and_disjoint():
    df = add_features(load_data())
    X_train, X_test, y_train, y_test, _, _ = split_data(df)
    assert (len(X_train), len(X_test)) == (8000, 2000)
    assert abs(y_train.mean() - y_test.mean()) < 0.002
    assert set(X_train.index).isdisjoint(X_test.index)
    assert list(X_train.columns) == ENG