import math
import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.collections import PathCollection
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]


def _run_task(monkeypatch, task_name):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    plt.close("all")
    return runpy.run_path(str(ROOT / task_name), run_name="__main__")


def _as_float(value):
    if hasattr(value, "shape"):
        return float(value.ravel()[0])
    if isinstance(value, (list, tuple)):
        return float(value[0])
    return float(value)


def _same_numbers(actual, expected, rel_tol=1e-6):
    assert len(actual) == len(expected)
    for left, right in zip(actual, expected):
        assert math.isclose(float(left), float(right), rel_tol=rel_tol, abs_tol=1e-6)


def _expected_study_scores():
    df = pd.read_csv(ROOT / "study_scores_dirty.csv")
    df = df.drop_duplicates().copy()
    df["hours"] = pd.to_numeric(
        df["hours"].astype(str).str.strip().str.replace("時間", "", regex=False),
        errors="coerce",
    )
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    return df.dropna().reset_index(drop=True)


def _expected_rooms():
    df = pd.read_csv(ROOT / "rooms_dirty.csv")
    df["room_size"] = pd.to_numeric(
        df["room_size"].astype(str).str.strip().str.replace("㎡", "", regex=False),
        errors="coerce",
    )
    df["rent"] = pd.to_numeric(
        df["rent"].astype(str).str.strip().str.replace("万円", "", regex=False),
        errors="coerce",
    )
    return df.drop_duplicates().dropna().reset_index(drop=True)


def _expected_ads():
    df = pd.read_json(ROOT / "ads_dirty.json")
    df["ad_cost"] = pd.to_numeric(
        df["ad_cost"].astype(str).str.strip().str.replace("万円", "", regex=False),
        errors="coerce",
    )
    df["sales"] = pd.to_numeric(
        df["sales"].astype(str).str.strip().str.replace("万円", "", regex=False),
        errors="coerce",
    )
    return df.drop_duplicates().dropna().reset_index(drop=True)


def _assert_clean_frame(actual, expected, columns):
    assert isinstance(actual, pd.DataFrame)
    assert actual.duplicated().sum() == 0
    assert actual[columns].isna().sum().sum() == 0
    for column in columns:
        assert pd.api.types.is_numeric_dtype(actual[column]), f"{column} must be numeric"

    actual_sorted = actual[columns].sort_values(columns).reset_index(drop=True)
    expected_sorted = expected[columns].sort_values(columns).reset_index(drop=True)
    assert len(actual_sorted) == len(expected_sorted)
    for column in columns:
        _same_numbers(actual_sorted[column].tolist(), expected_sorted[column].tolist())


def _axes():
    return [axis for number in plt.get_fignums() for axis in plt.figure(number).axes]


def _assert_graph_has_labels():
    axes = _axes()
    assert axes, "the task must create a matplotlib graph"
    assert any(axis.get_title() for axis in axes), "the task must set a graph title"
    assert any(axis.get_xlabel() for axis in axes), "the task must set the x-axis label"
    assert any(axis.get_ylabel() for axis in axes), "the task must set the y-axis label"


def _scatter_collections(point_count=None):
    collections = [
        collection
        for axis in _axes()
        for collection in axis.collections
        if isinstance(collection, PathCollection)
    ]
    if point_count is None:
        return collections
    return [collection for collection in collections if len(collection.get_offsets()) == point_count]


def test_task01_predicts_score_for_six_hours(monkeypatch):
    result = _run_task(monkeypatch, "task01.py")
    expected = _expected_study_scores()

    assert "df" in result, "task01.py must read study_scores_dirty.csv into df"
    assert "df_clean" in result, "task01.py must create df_clean"
    _assert_clean_frame(result["df_clean"], expected, ["hours", "score"])
    assert "model" in result, "task01.py must create a variable named model"
    assert isinstance(result["model"], LinearRegression)
    assert "predicted_score" in result, "task01.py must create predicted_score"
    assert math.isclose(_as_float(result["predicted_score"]), 90.0, rel_tol=1e-6)
    _assert_graph_has_labels()
    assert _scatter_collections(5), "task01.py must draw the cleaned data as a scatter plot"
    assert _scatter_collections(1), "task01.py must draw the predicted point"


def test_task02_saves_slope_and_intercept(monkeypatch):
    result = _run_task(monkeypatch, "task02.py")
    expected = _expected_study_scores()

    assert "df_clean" in result, "task02.py must create df_clean"
    _assert_clean_frame(result["df_clean"], expected, ["hours", "score"])
    assert "slope" in result, "task02.py must create slope"
    assert "intercept" in result, "task02.py must create intercept"
    assert math.isclose(float(result["slope"]), 10.0, rel_tol=1e-6)
    assert math.isclose(float(result["intercept"]), 30.0, rel_tol=1e-6)
    assert "predicted_y" in result, "task02.py must create predicted_y"
    _same_numbers(result["predicted_y"], [40, 50, 60, 70, 80])
    _assert_graph_has_labels()
    assert _scatter_collections(5), "task02.py must draw the cleaned data as a scatter plot"
    lines = [line for axis in _axes() for line in axis.lines if len(line.get_ydata()) == 5]
    assert lines, "task02.py must draw the regression line"


def test_task03_predicts_multiple_rents(monkeypatch):
    result = _run_task(monkeypatch, "task03.py")
    expected = _expected_rooms()

    assert "df_clean" in result, "task03.py must create df_clean"
    _assert_clean_frame(result["df_clean"], expected, ["room_size", "rent"])
    assert "new_rooms" in result, "task03.py must create new_rooms"
    assert result["new_rooms"] == [[55], [60], [65]]
    assert "predicted_rents" in result, "task03.py must create predicted_rents"
    _same_numbers(result["predicted_rents"], [13.0, 14.0, 15.0])
    _assert_graph_has_labels()
    assert _scatter_collections(7), "task03.py must draw the cleaned data as a scatter plot"
    assert _scatter_collections(3), "task03.py must draw the predicted rents"


def test_task04_draws_scatter_and_regression_line(monkeypatch):
    result = _run_task(monkeypatch, "task04.py")
    expected = _expected_study_scores()

    assert "df_clean" in result, "task04.py must create df_clean"
    _assert_clean_frame(result["df_clean"], expected, ["hours", "score"])
    assert "predicted_y" in result, "task04.py must create predicted_y"
    _same_numbers(result["predicted_y"], [40, 50, 60, 70, 80])

    axes = _axes()
    assert axes, "task04.py must create a graph"
    assert any(axis.get_title() for axis in axes), "task04.py must set a graph title"
    assert any(axis.get_xlabel() for axis in axes), "task04.py must set the x-axis label"
    assert any(axis.get_ylabel() for axis in axes), "task04.py must set the y-axis label"

    assert _scatter_collections(5), "task04.py must draw a scatter plot"

    lines = [line for axis in axes for line in axis.lines if len(line.get_ydata()) == 5]
    assert lines, "task04.py must draw the regression line"
    _same_numbers(lines[0].get_ydata(), [40, 50, 60, 70, 80])


def test_task05_evaluates_test_data(monkeypatch):
    result = _run_task(monkeypatch, "task05.py")

    expected = _expected_ads()
    assert "df_clean" in result, "task05.py must create df_clean"
    _assert_clean_frame(result["df_clean"], expected, ["ad_cost", "sales"])

    X = expected[["ad_cost"]]
    y = expected["sales"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
    model = LinearRegression()
    model.fit(X_train, y_train)
    expected_predictions = model.predict(X_test)
    expected_mse = mean_squared_error(y_test, expected_predictions)
    expected_r2 = r2_score(y_test, expected_predictions)

    for name in ["X_train", "X_test", "y_train", "y_test", "predictions", "mse", "r2"]:
        assert name in result, f"task05.py must create {name}"

    _same_numbers(result["predictions"], expected_predictions)
    assert math.isclose(float(result["mse"]), expected_mse, rel_tol=1e-6)
    assert math.isclose(float(result["r2"]), expected_r2, rel_tol=1e-6)
    _assert_graph_has_labels()
    test_scatters = _scatter_collections(len(y_test))
    assert len(test_scatters) >= 2, "task05.py must draw both true and predicted test data"
