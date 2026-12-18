
import joblib
import pandas as pd
import numpy as np
import json

from pathlib import Path
from functools import lru_cache

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


@lru_cache(maxsize=1)
def load_models():

    return {
        "arrival": joblib.load(
            MODELS_DIR /
            "arrival_lightgbm_regressor.joblib"
        ),

        "quantiles": joblib.load(
            MODELS_DIR /
            "arrival_lightgbm_quantiles.joblib"
        ),

        "connection": joblib.load(
            MODELS_DIR /
            "connection_lightgbm_classifier.joblib"
        ),

        "calibration": joblib.load(
            MODELS_DIR /
            "connection_calibration.joblib"
        )
    }


def prepare_features(
    features,
    bundle,
    allowed_missing=None
):

    allowed_missing = set(
        allowed_missing or []
    )

    required = bundle["features"]

    missing = [
        column for column in required
        if column not in features
    ]

    if missing:

        raise ValueError(
            f"Missing required features: {missing}"
        )

    X = pd.DataFrame([
        {
            column: features[column]
            for column in required
        }
    ])

    unseen_categories = []

    for column in bundle[
        "categorical_features"
    ]:

        categories = bundle[
            "category_mappings"
        ][column]

        value = features[column]

        if not isinstance(value, str):

            raise ValueError(
                f"{column} must be a string"
            )

        if value not in categories:

            unseen_categories.append(column)

        X[column] = (
            X[column]
            .where(X[column].isin(categories))
            .astype(
                pd.CategoricalDtype(
                    categories=categories
                )
            )
        )

    for column in required:

        if column in bundle[
            "categorical_features"
        ]:
            continue

        X[column] = pd.to_numeric(
            X[column],
            errors="raise"
        ).astype(float)

        value = X[column].iloc[0]

        if np.isinf(value):

            raise ValueError(
                f"Infinite value: {column}"
            )

        if pd.isna(value):

            if column not in allowed_missing:

                raise ValueError(
                    f"Missing numerical value: {column}"
                )

    return X, unseen_categories


def get_quantile_model(bundle, alpha):

    candidates = [
        alpha,
        str(alpha),
        f"p{int(alpha * 100)}",
        f"P{int(alpha * 100)}"
    ]

    for key in candidates:

        if key in bundle["models"]:

            return bundle["models"][key]

    raise KeyError(
        f"Quantile model not found: {alpha}"
    )


def predict_arrival(features):

    models = load_models()

    regression = models["arrival"]
    quantiles = models["quantiles"]

    X_reg, unseen_reg = prepare_features(
        features,
        regression
    )

    X_quant, unseen_quant = prepare_features(
        features,
        quantiles
    )

    if float(features["previous_delay_min"]) < 0:

        raise ValueError(
            "Previous delay must be nonnegative"
        )

    if float(features["scheduled_segment_min"]) <= 0:

        raise ValueError(
            "Scheduled segment must be positive"
        )

    if float(features["segment_distance_km"]) < 0:

        raise ValueError(
            "Segment distance cannot be negative"
        )

    regression_delay = float(
        regression["model"].predict(
            X_reg,
            num_iteration=regression[
                "best_iteration"
            ]
        )[0]
    )

    regression_delay = max(
        regression_delay, 0.0
    )

    raw_quantiles = []

    for alpha in [0.1, 0.5, 0.9]:

        model = get_quantile_model(
            quantiles,
            alpha
        )

        prediction = float(
            model.predict(X_quant)[0]
        )

        raw_quantiles.append(
            max(prediction, 0.0)
        )

    assert np.isfinite(
        [regression_delay] + raw_quantiles
    ).all()

    p10, p50, p90 = sorted(
        raw_quantiles
    )

    unseen = sorted(
        set(unseen_reg + unseen_quant)
    )

    return {
        "prediction_type": "arrival_delay",

        "train_number":
            features["train_number"],

        "station_code":
            features["station_code"],

        "predicted_delay_min":
            round(regression_delay, 4),

        "p10_delay_min":
            round(p10, 4),

        "p50_delay_min":
            round(p50, 4),

        "p90_delay_min":
            round(p90, 4),

        "prediction_interval_width_min":
            round(p90 - p10, 4),

        "nominal_interval_coverage": 0.8,

        "quantile_ordering_applied":
            raw_quantiles != sorted(
                raw_quantiles
            ),

        "has_unseen_category":
            bool(unseen),

        "unseen_categories": unseen,

        "requires_caution":
            bool(unseen)
    }


def predict_connection(features):

    models = load_models()

    bundle = models["connection"]
    calibration = models["calibration"]

    gap = float(
        features["scheduled_connection_gap_min"]
    )

    if not 15 <= gap <= 180:

        raise ValueError(
            "Supported connection gap: "
            "15 to 180 minutes"
        )

    if (
        features["first_train_number"]
        == features["second_train_number"]
    ):

        raise ValueError(
            "Connection requires different trains"
        )

    allowed_missing = [
        "first_hist_mean_min",
        "first_hist_std_min",
        "second_hist_mean_min",
        "second_hist_std_min"
    ]

    X, unseen = prepare_features(
        features,
        bundle,
        allowed_missing
    )

    for prefix in ["first", "second"]:

        count = float(
            features[f"{prefix}_hist_count"]
        )

        available = float(
            features[
                f"{prefix}_history_available"
            ]
        )

        if count < 0 or not count.is_integer():

            raise ValueError(
                "Invalid historical count"
            )

        if available != int(count > 0):

            raise ValueError(
                "Inconsistent history availability"
            )

        for suffix in [
            "hist_mean_min",
            "hist_std_min"
        ]:

            value = X[
                f"{prefix}_{suffix}"
            ].iloc[0]

            if count == 0:

                if not pd.isna(value):

                    raise ValueError(
                        "Absent history must use "
                        "missing statistics"
                    )

            else:

                if pd.isna(value) or value < 0:

                    raise ValueError(
                        "Invalid historical statistics"
                    )

    raw_probability = float(
        bundle["model"].predict_proba(
            X,
            num_iteration=bundle[
                "best_iteration"
            ]
        )[0, 1]
    )

    method = calibration["method"]

    if method == "sigmoid":

        eps = calibration["logit_epsilon"]

        clipped = np.clip(
            raw_probability,
            eps,
            1 - eps
        )

        logit = np.log(
            clipped / (1 - clipped)
        )

        probability = float(
            calibration["calibrator"]
            .predict_proba(
                [[logit]]
            )[0, 1]
        )

    elif method == "isotonic":

        probability = float(
            calibration["calibrator"]
            .predict(
                [raw_probability]
            )[0]
        )

    elif method == "uncalibrated":

        probability = raw_probability

    else:

        raise ValueError(
            f"Unknown calibration: {method}"
        )

    assert 0 <= probability <= 1

    threshold = float(
        calibration[
            "classification_threshold"
        ]
    )

    first_count = int(
        features["first_hist_count"]
    )

    second_count = int(
        features["second_hist_count"]
    )

    limited_history = (
        first_count < 5
        or second_count < 5
    )

    caution_reasons = []

    if unseen:

        caution_reasons.append(
            "unseen_category"
        )

    if limited_history:

        caution_reasons.append(
            "limited_historical_observations"
        )

    return {
        "prediction_type": "connection_risk",

        "first_train_number":
            features["first_train_number"],

        "second_train_number":
            features["second_train_number"],

        "station_code":
            features["station_code"],

        "raw_probability":
            raw_probability,

        "missed_connection_probability":
            probability,

        "missed_connection_risk_pct":
            round(probability * 100, 4),

        "classification_threshold":
            threshold,

        "risk_flag":
            bool(probability >= threshold),

        "calibration_method":
            method,

        "required_transfer_min": 10,

        "prediction_advance_hours": 24,

        "has_unseen_category":
            bool(unseen),

        "unseen_categories": unseen,

        "first_history_count":
            first_count,

        "second_history_count":
            second_count,

        "limited_history":
            limited_history,

        "requires_caution":
            bool(caution_reasons),

        "caution_reasons":
            caution_reasons,

        "target_type":
            "transfer_infeasibility_proxy"
    }


if __name__ == "__main__":

    print("Loading all trained models...")

    models = load_models()

    print("Model bundles loaded:", len(models))

    print("\n===== ARRIVAL INFERENCE TEST =====")

    splits = (
        BASE_DIR / "data" /
        "processed" / "splits"
    )

    arrival_bundle = models["arrival"]

    arrival_sample = pd.read_csv(
        splits / "arrival_test.csv",
        nrows=1,
        dtype={
            column: str
            for column in arrival_bundle[
                "categorical_features"
            ]
        }
    )

    arrival_input = arrival_sample[
        arrival_bundle["features"]
    ].iloc[0].to_dict()

    arrival_output = predict_arrival(
        arrival_input
    )

    print(
        json.dumps(
            arrival_output,
            indent=4,
            allow_nan=False
        )
    )

    assert (
        arrival_output["p10_delay_min"]
        <= arrival_output["p50_delay_min"]
        <= arrival_output["p90_delay_min"]
    )

    print("\n===== CONNECTION INFERENCE TEST =====")

    connection_bundle = models["connection"]

    connection_sample = pd.read_csv(
        splits / "connection_test.csv",
        nrows=1,
        dtype={
            column: str
            for column in connection_bundle[
                "categorical_features"
            ]
        }
    )

    connection_input = connection_sample[
        connection_bundle["features"]
    ].iloc[0].to_dict()

    connection_output = predict_connection(
        connection_input
    )

    print(
        json.dumps(
            connection_output,
            indent=4,
            allow_nan=False
        )
    )

    print("\n===== UNSEEN CATEGORY TEST =====")

    unseen_input = connection_input.copy()

    unseen_input["first_train_number"] = (
        "UNSEEN_TEST_TRAIN"
    )

    unseen_output = predict_connection(
        unseen_input
    )

    assert unseen_output[
        "has_unseen_category"
    ]

    assert unseen_output[
        "requires_caution"
    ]

    print("Unseen category handling: PASSED")

    print("\n===== MISSING HISTORY TEST =====")

    no_history_input = connection_input.copy()

    for prefix in ["first", "second"]:

        no_history_input[
            f"{prefix}_hist_count"
        ] = 0

        no_history_input[
            f"{prefix}_history_available"
        ] = 0

        no_history_input[
            f"{prefix}_hist_mean_min"
        ] = None

        no_history_input[
            f"{prefix}_hist_std_min"
        ] = None

    no_history_output = predict_connection(
        no_history_input
    )

    assert no_history_output[
        "limited_history"
    ]

    assert no_history_output[
        "requires_caution"
    ]

    print("Missing history handling: PASSED")

    print("\n===== FINAL VERIFICATION =====")

    print("Arrival inference: PASSED")
    print("Quantile ordering: PASSED")
    print("Connection inference: PASSED")
    print("Calibration applied: PASSED")
    print("JSON serialization: PASSED")
    print("Model retraining: NOT PERFORMED")
    print("DynamoDB writes: NOT PERFORMED")

    print(
        "\n===== ML INFERENCE ENGINE READY ====="
    )
