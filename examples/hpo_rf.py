"""Hyperparameter search for the container CPU forecast random forest (the model of ``resumable_rf.py``).

Runs on the HPO platform, not on the Meta-Orchestrator: the platform reads the ``@parameter`` ranges and the
``@objective`` below, then calls ``train`` once per trial with a sampled configuration and the dataset path.
The objective is the mean absolute error on a validation slice cut from the end of the training window, so the
chronological test window that the training pipeline reports on stays untouched. The best configuration comes
back as the run's ``suggested_training_config`` and feeds a training of ``resumable_rf`` (``n_estimators``,
``max_depth``, ``min_samples_split``, ``min_samples_leaf`` are hyperparameters of that pipeline).

Only the platform image's libraries are used (pandas, numpy, scikit-learn, hpo_sdk).
"""

from hpo_sdk import objective, parameter

FEATURE_NAMES = ["cpu_percent", "memory_used_mib", "pids"]
MEMORY_FACTORS = {
    "B": 1, "kB": 1000, "KB": 1000, "MB": 1000**2, "GB": 1000**3, "TB": 1000**4,
    "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3, "TiB": 1024**4,
}
TEST_SIZE = 0.2        # the training pipeline's default chronological test window
VALIDATION_SIZE = 0.2  # share of the training window held out for the search


def _pairs(df):
    """Same feature and target construction as the training pipeline: the next CPU value per container."""
    import numpy as np
    import pandas as pd

    required = ["timestamp", "container_name", "cpu_percent", "memory_usage", "pids"]
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing telemetry columns: {sorted(missing)}")
    data = df[required].copy()
    if data.isna().any().any():
        raise ValueError("Required telemetry columns contain missing values.")
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data["cpu_percent"] = pd.to_numeric(data["cpu_percent"].astype(str).str.strip().str.removesuffix("%"))
    memory = data["memory_usage"].astype(str).str.split("/", n=1).str[0].str.extract(
        r"^\s*(\d+(?:\.\d+)?)\s*(B|kB|KB|MB|GB|TB|KiB|MiB|GiB|TiB)\s*$"
    )
    data["memory_used_mib"] = pd.to_numeric(memory[0]) * memory[1].map(MEMORY_FACTORS) / 1024**2
    data["pids"] = pd.to_numeric(data["pids"])
    features = data[FEATURE_NAMES].to_numpy(dtype=np.float32)
    if not np.isfinite(features).all() or (features < 0).any():
        raise ValueError("Telemetry must have finite nonnegative features and supported memory units.")
    data = data.sort_values(["container_name", "timestamp"])
    groups = data.groupby("container_name", sort=False)
    data["next_cpu_percent"] = groups["cpu_percent"].shift(-1)
    data["target_timestamp"] = groups["timestamp"].shift(-1)
    return data.dropna(subset=["target_timestamp"])


def _search_split(pairs):
    """Training window of the pipeline's split, cut once more: (fit, validation) pairs in time order."""
    times = sorted(pairs["timestamp"].drop_duplicates().tolist())
    cutoff = times[int(len(times) * (1 - TEST_SIZE))]
    window = pairs.loc[pairs["target_timestamp"] < cutoff]
    stamps = sorted(window["timestamp"].drop_duplicates().tolist())
    if len(stamps) < 10:
        raise ValueError("Not enough distinct timestamps for a search split.")
    edge = stamps[int(len(stamps) * (1 - VALIDATION_SIZE))]
    fit = window.loc[window["target_timestamp"] < edge]
    valid = window.loc[window["timestamp"] >= edge]
    if fit.empty or len(valid) < 2:
        raise ValueError("The search split needs fitting pairs and at least two validation pairs.")
    return fit, valid


@parameter("n_estimators", int, low=20, high=300)
@parameter("max_depth", int, low=3, high=30)
@parameter("min_samples_split", int, low=2, high=20)
@parameter("min_samples_leaf", int, low=1, high=10)
@objective("val_mae", direction="minimize")
def train(n_estimators, max_depth, min_samples_split, min_samples_leaf, dataset_path):
    import pandas as pd
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error

    fit, valid = _search_split(_pairs(pd.read_csv(dataset_path)))
    forest = RandomForestRegressor(
        n_estimators=int(n_estimators), max_depth=int(max_depth), min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf), random_state=42,
        n_jobs=1,  # Ray runs the trials in parallel; sklearn stays single-threaded inside a trial
    )
    forest.fit(fit[FEATURE_NAMES].to_numpy(dtype="float32"), fit["next_cpu_percent"].to_numpy(dtype="float32"))
    predicted = forest.predict(valid[FEATURE_NAMES].to_numpy(dtype="float32"))
    return {"val_mae": float(mean_absolute_error(valid["next_cpu_percent"].to_numpy(dtype="float32"), predicted))}
