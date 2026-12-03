"""Tests for scaling, sequence building and the chronological train/val/test split (no TensorFlow)."""

import numpy as np
import pandas as pd
import pytest

from preprocessing import PriceScaler, build_datasets, make_sequences, split_index


# ---------- PriceScaler ----------
def test_scaler_maps_training_range_to_0_1_and_back():
    values = np.array([10.0, 20.0, 30.0, 50.0])
    scaler = PriceScaler().fit(values)
    scaled = scaler.transform(values)
    assert scaled.min() == 0 and scaled.max() == 1
    np.testing.assert_allclose(scaler.inverse_transform(scaled), values)


def test_scaler_values_outside_training_range_leave_0_1():
    scaler = PriceScaler().fit(np.array([0.0, 10.0]))
    assert scaler.transform(np.array([15.0]))[0] == pytest.approx(1.5)
    assert scaler.transform(np.array([-5.0]))[0] == pytest.approx(-0.5)


def test_scaler_rejects_constant_and_empty_data():
    with pytest.raises(ValueError, match="constant"):
        PriceScaler().fit(np.array([5.0, 5.0, 5.0]))
    with pytest.raises(ValueError, match="empty"):
        PriceScaler().fit(np.array([]))


def test_unfitted_scaler_raises():
    for call in (lambda s: s.transform([1.0]), lambda s: s.inverse_transform([0.5]), lambda s: s.to_dict()):
        with pytest.raises(RuntimeError):
            call(PriceScaler())


def test_scaler_dict_roundtrip():
    original = PriceScaler().fit(np.array([3.0, 9.0]))
    copy = PriceScaler.from_dict(original.to_dict())
    np.testing.assert_allclose(copy.transform(np.array([6.0])), original.transform(np.array([6.0])))


# ---------- make_sequences ----------
def test_sequences_hold_consecutive_values_and_the_next_value():
    X, y = make_sequences(np.arange(10.0), 3)
    assert X.shape == (7, 3, 1) and y.shape == (7,)
    assert X[0, :, 0].tolist() == [0, 1, 2] and y[0] == 3
    assert X[-1, :, 0].tolist() == [6, 7, 8] and y[-1] == 9
    assert all(X[i, -1, 0] + 1 == y[i] for i in range(len(y)))      # target always follows its window


def test_sequences_are_copies_not_views():
    values = np.arange(10.0)
    X, y = make_sequences(values, 3)
    X[0, 0, 0] = 999
    y[0] = 999
    assert values[0] == 0 and values[3] == 3


def test_sequences_window_of_one():
    X, y = make_sequences(np.array([1.0, 2.0, 3.0]), 1)
    assert X[:, 0, 0].tolist() == [1, 2] and y.tolist() == [2, 3]


@pytest.mark.parametrize("window", [0, -1, 5, 6])
def test_sequences_reject_invalid_window(window):
    with pytest.raises(ValueError):
        make_sequences(np.arange(5.0), window)


# ---------- split_index ----------
def test_split_index_by_fraction():
    assert split_index(100, 0.2) == 80
    assert split_index(10, 0.25) == 8


def test_split_index_by_date():
    dates = pd.bdate_range("2020-01-01", periods=50)
    assert split_index(50, dates=dates, test_start=str(dates[30].date())) == 30
    assert split_index(50, dates=dates, test_start="2030-01-01") == 50       # after the data -> no test rows


@pytest.mark.parametrize("fraction", [0, 1, -0.2, 1.5])
def test_split_index_rejects_bad_fraction(fraction):
    with pytest.raises(ValueError):
        split_index(100, fraction)


# ---------- build_datasets: alignment and leakage ----------
@pytest.fixture
def prices():
    """200 business days with prices 1, 2, ..., 200 so every index is easy to reason about."""
    return pd.Series(np.arange(1, 201, dtype=float), index=pd.bdate_range("2020-01-01", periods=200))


def test_test_set_covers_exactly_the_held_out_period(prices):
    ds = build_datasets(prices, window=10, test_fraction=0.25)          # split = 150
    assert ds.split == 150
    assert len(ds.X_test) == len(ds.y_test) == len(ds.test_dates) == len(ds.actual_test) == 50
    np.testing.assert_array_equal(ds.actual_test, np.arange(151, 201))
    assert ds.test_dates[0] == prices.index[150] and ds.test_dates[-1] == prices.index[-1]


def test_scaled_targets_convert_back_to_actual_prices(prices):
    ds = build_datasets(prices, window=10, test_fraction=0.25)
    np.testing.assert_allclose(ds.scaler.inverse_transform(ds.y_test), ds.actual_test)


def test_first_test_window_ends_on_last_training_day(prices):
    ds = build_datasets(prices, window=10, test_fraction=0.25)
    window_prices = ds.scaler.inverse_transform(ds.X_test[0, :, 0])
    np.testing.assert_allclose(window_prices, np.arange(141, 151))      # days just before the test period
    assert ds.actual_test[0] == 151                                      # ... and it predicts the next day


def test_scaler_uses_training_prices_only(prices):
    ds = build_datasets(prices, window=10, test_fraction=0.25)
    assert ds.scaler.data_min == 1 and ds.scaler.data_max == 150         # NOT 200: no peeking at the test period
    assert ds.y_test.max() > 1                                           # test values lie beyond the training range


def test_training_targets_never_come_from_the_test_period(prices):
    ds = build_datasets(prices, window=10, test_fraction=0.25, val_fraction=0.1)
    train_val_targets = ds.scaler.inverse_transform(np.concatenate([ds.y_train, ds.y_val]))
    assert train_val_targets.max() == 150 and train_val_targets.min() == 11
    assert len(ds.y_train) + len(ds.y_val) == 150 - 10


def test_validation_set_is_the_chronological_end_of_training(prices):
    ds = build_datasets(prices, window=10, test_fraction=0.25, val_fraction=0.1)
    assert len(ds.y_val) == 14 and len(ds.y_train) == 126
    assert ds.y_val.min() > ds.y_train.max()                             # prices increase, so later = larger


def test_naive_baseline_is_the_previous_days_price(prices):
    ds = build_datasets(prices, window=10, test_fraction=0.25)
    np.testing.assert_array_equal(ds.naive_test, np.arange(150, 200))
    np.testing.assert_array_equal(ds.naive_test + 1, ds.actual_test)


def test_test_start_date_matches_equivalent_fraction(prices):
    by_date = build_datasets(prices, window=10, test_start=str(prices.index[150].date()))
    by_fraction = build_datasets(prices, window=10, test_fraction=0.25)
    assert by_date.split == by_fraction.split
    np.testing.assert_array_equal(by_date.y_test, by_fraction.y_test)


def test_sizes_summary(prices):
    assert build_datasets(prices, window=10, test_fraction=0.25).sizes() == {
        "train": 126, "val": 14, "test": 50, "train_rows": 150}


def test_training_period_too_short_for_the_window(prices):
    with pytest.raises(ValueError, match="too few"):
        build_datasets(prices, window=150, test_fraction=0.25)


def test_empty_test_period_rejected(prices):
    with pytest.raises(ValueError, match="test period is empty"):
        build_datasets(prices, window=10, test_start="2035-01-01")


@pytest.mark.parametrize("val_fraction", [0, 1, -0.1])
def test_bad_validation_fraction_rejected(prices, val_fraction):
    with pytest.raises(ValueError):
        build_datasets(prices, window=10, val_fraction=val_fraction)
