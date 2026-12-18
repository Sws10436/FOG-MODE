
import pandas as pd
import numpy as np
import json
import time

from pathlib import Path
from functools import lru_cache

from ml_inference import predict_connection

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

PREDICTION_ADVANCE_HOURS = 24

ARRIVAL_PATH = (
    PROCESSED_DIR /
    "historical_arrival_statistics.csv"
)

DEPARTURE_PATH = (
    PROCESSED_DIR /
    "historical_departure_statistics.csv"
)


@lru_cache(maxsize=2)
def load_history(event_type):

    if event_type == "arrival":

        path = ARRIVAL_PATH
        expected_records = 718279

    elif event_type == "departure":

        path = DEPARTURE_PATH
        expected_records = 708696

    else:

        raise ValueError(
            "Invalid event type"
        )

    print(
        f"Loading {event_type} history...",
        flush=True
    )

    columns = [
        "train_number",
        "station_code",
        "event_datetime",
        f"{event_type}_hist_count",
        f"{event_type}_hist_mean_min",
        f"{event_type}_hist_std_min"
    ]

    df = pd.read_csv(
        path,
        usecols=columns,
        dtype={
            "train_number": str,
            "station_code": str
        },
        parse_dates=["event_datetime"]
    )

    assert len(df) == expected_records
    assert df.notna().all().all()

    assert not df.duplicated([
        "train_number",
        "station_code",
        "event_datetime"
    ]).any()

    numeric_columns = columns[3:]

    assert np.isfinite(
        df[numeric_columns].to_numpy(
            dtype=float
        )
    ).all()

    assert (
        df[numeric_columns] >= 0
    ).all().all()

    counts = df[
        f"{event_type}_hist_count"
    ]

    assert counts.gt(0).all()
    assert counts.mod(1).eq(0).all()

    earliest_event = df[
        "event_datetime"
    ].min()

    latest_event = df[
        "event_datetime"
    ].max()

    df = df.set_index([
        "train_number",
        "station_code",
        "event_datetime"
    ]).sort_index()

    print(
        f"{event_type.capitalize()} records:",
        len(df)
    )

    print(
        "History range:",
        earliest_event,
        "to",
        latest_event
    )

    return df, latest_event


def normalize_timestamp(value):

    timestamp = pd.Timestamp(value)

    if pd.isna(timestamp):

        raise ValueError(
            "Invalid timestamp"
        )

    # Historical timestamps use local
    # Indian railway clock times.

    if timestamp.tzinfo is not None:

        timestamp = (
            timestamp
            .tz_convert("Asia/Kolkata")
            .tz_localize(None)
        )

    return timestamp


def lookup_history(
    train_number,
    station_code,
    cutoff,
    event_type
):

    if not isinstance(train_number, str):

        raise ValueError(
            "Train number must be a string"
        )

    if not isinstance(station_code, str):

        raise ValueError(
            "Station code must be a string"
        )

    cutoff = normalize_timestamp(cutoff)

    history, latest_event = load_history(
        event_type
    )

    empty_result = {
        "count": 0,
        "mean_min": None,
        "std_min": None,
        "available": 0,
        "history_timestamp": None
    }

    try:

        records = history.loc[
            (train_number, station_code), :
        ]

    except KeyError:

        return empty_result

    # side="left" excludes events occurring
    # exactly at the prediction cutoff.

    position = (
        records.index.searchsorted(
            cutoff,
            side="left"
        ) - 1
    )

    if position < 0:

        return empty_result

    row = records.iloc[position]

    event_timestamp = records.index[position]

    assert event_timestamp < cutoff

    return {
        "count": int(
            row[f"{event_type}_hist_count"]
        ),

        "mean_min": float(
            row[f"{event_type}_hist_mean_min"]
        ),

        "std_min": float(
            row[f"{event_type}_hist_std_min"]
        ),

        "available": 1,

        "history_timestamp":
            event_timestamp.isoformat()
    }


def build_connection_features(
    first_train_number,
    second_train_number,
    station_code,
    railway_zone,
    scheduled_arrival,
    scheduled_departure
):

    for value in [
        first_train_number,
        second_train_number,
        station_code,
        railway_zone
    ]:

        if not isinstance(value, str):

            raise ValueError(
                "Train, station and zone "
                "identifiers must be strings"
            )

        if not value.strip():

            raise ValueError(
                "Empty identifier"
            )

    if first_train_number == second_train_number:

        raise ValueError(
            "Connection requires different trains"
        )

    arrival = normalize_timestamp(
        scheduled_arrival
    )

    departure = normalize_timestamp(
        scheduled_departure
    )

    gap = (
        departure - arrival
    ).total_seconds() / 60

    if not 15 <= gap <= 180:

        raise ValueError(
            "Supported scheduled gap: "
            "15 to 180 minutes"
        )

    cutoff = arrival - pd.Timedelta(
        hours=PREDICTION_ADVANCE_HOURS
    )

    first = lookup_history(
        first_train_number,
        station_code,
        cutoff,
        "arrival"
    )

    second = lookup_history(
        second_train_number,
        station_code,
        cutoff,
        "departure"
    )

    features = {
        "first_train_number":
            first_train_number,

        "second_train_number":
            second_train_number,

        "station_code": station_code,

        "railway_zone": railway_zone,

        "scheduled_connection_gap_min":
            float(gap),

        "first_hist_mean_min":
            first["mean_min"],

        "first_hist_std_min":
            first["std_min"],

        "first_hist_count":
            first["count"],

        "second_hist_mean_min":
            second["mean_min"],

        "second_hist_std_min":
            second["std_min"],

        "second_hist_count":
            second["count"],

        "first_history_available":
            first["available"],

        "second_history_available":
            second["available"],

        "scheduled_arrival_hour":
            arrival.hour,

        "scheduled_departure_hour":
            departure.hour,

        "weekday":
            arrival.day_of_week,

        "is_weekend":
            int(arrival.day_of_week >= 5),

        "is_overnight_connection":
            int(arrival.date() != departure.date())
    }

    assert len(features) == 18

    _, latest_arrival = load_history("arrival")
    _, latest_departure = load_history("departure")

    history_beyond_dataset = bool(
        cutoff > min(
            latest_arrival,
            latest_departure
        )
    )

    metadata = {
        "prediction_cutoff":
            cutoff.isoformat(),

        "scheduled_arrival":
            arrival.isoformat(),

        "scheduled_departure":
            departure.isoformat(),

        "first_history_timestamp":
            first["history_timestamp"],

        "second_history_timestamp":
            second["history_timestamp"],

        "history_source":
            "September 2024 historical dataset",

        "history_beyond_dataset":
            history_beyond_dataset,

        "timezone": "Asia/Kolkata"
    }

    return features, metadata


def predict_connection_from_schedule(
    first_train_number,
    second_train_number,
    station_code,
    railway_zone,
    scheduled_arrival,
    scheduled_departure
):

    features, metadata = (
        build_connection_features(
            first_train_number,
            second_train_number,
            station_code,
            railway_zone,
            scheduled_arrival,
            scheduled_departure
        )
    )

    result = predict_connection(features)

    result.update(metadata)

    if metadata["history_beyond_dataset"]:

        result["requires_caution"] = True

        result["caution_reasons"].append(
            "historical_dataset_not_current"
        )

    return result


if __name__ == "__main__":

    start = time.perf_counter()

    print(
        "\n===== LOADING HISTORICAL DATA ====="
    )

    load_history("arrival")
    load_history("departure")

    print(
        "\n===== FEATURE RECONSTRUCTION TEST ====="
    )

    # Reconstruct existing historical features
    # and compare against the original dataset.

    samples = pd.read_csv(
        PROCESSED_DIR /
        "connection_prediction_features.csv",

        nrows=200,

        dtype={
            "first_train_number": str,
            "second_train_number": str,
            "station_code": str,
            "railway_zone": str
        }
    )

    # Include later dates with available history.

    test_samples = pd.read_csv(
        PROCESSED_DIR /
        "splits" /
        "connection_test.csv",

        nrows=200,

        dtype={
            "first_train_number": str,
            "second_train_number": str,
            "station_code": str,
            "railway_zone": str
        }
    )

    samples = pd.concat(
        [samples, test_samples],
        ignore_index=True
    )

    checked = 0

    for _, row in samples.iterrows():

        arrival = (
            pd.Timestamp(row["prediction_cutoff"])
            + pd.Timedelta(hours=24)
        )

        departure = arrival + pd.Timedelta(
            minutes=float(
                row["scheduled_connection_gap_min"]
            )
        )

        features, metadata = (
            build_connection_features(
                row["first_train_number"],
                row["second_train_number"],
                row["station_code"],
                row["railway_zone"],
                arrival,
                departure
            )
        )

        for column, value in features.items():

            expected = row[column]

            if pd.isna(expected):

                assert pd.isna(value), column

            elif isinstance(value, str):

                assert value == expected, column

            else:

                assert np.isclose(
                    value,
                    float(expected),
                    rtol=1e-8,
                    atol=1e-8
                ), column

        for column in [
            "first_history_timestamp",
            "second_history_timestamp"
        ]:

            expected = row[column]
            reconstructed = metadata[column]

            if pd.isna(expected):

                assert reconstructed is None

            else:

                assert (
                    pd.Timestamp(reconstructed)
                    == pd.Timestamp(expected)
                )

        checked += 1

    print(
        "Reconstructed samples:", checked
    )

    print(
        "Original feature comparison: PASSED"
    )

    print(
        "Historical timestamp comparison: PASSED"
    )

    print(
        "\n===== COMPLETE PREDICTION TEST ====="
    )

    row = test_samples.iloc[0]

    arrival = (
        pd.Timestamp(row["prediction_cutoff"])
        + pd.Timedelta(hours=24)
    )

    departure = arrival + pd.Timedelta(
        minutes=float(
            row["scheduled_connection_gap_min"]
        )
    )

    result = predict_connection_from_schedule(
        row["first_train_number"],
        row["second_train_number"],
        row["station_code"],
        row["railway_zone"],
        arrival,
        departure
    )

    print(
        json.dumps(
            result,
            indent=4,
            allow_nan=False
        )
    )

    print(
        "\n===== UNKNOWN TRAIN TEST ====="
    )

    unknown = lookup_history(
        "UNSEEN_TEST_TRAIN",
        row["station_code"],
        arrival,
        "arrival"
    )

    assert unknown["count"] == 0
    assert unknown["mean_min"] is None

    print("Unknown train handling: PASSED")

    print(
        "\n===== FUTURE DATE CAUTION TEST ====="
    )

    future_arrival = pd.Timestamp(
        "2027-01-15 10:00:00"
    )

    future_departure = (
        future_arrival
        + pd.Timedelta(minutes=60)
    )

    future_result = (
        predict_connection_from_schedule(
            row["first_train_number"],
            row["second_train_number"],
            row["station_code"],
            row["railway_zone"],
            future_arrival,
            future_departure
        )
    )

    assert future_result[
        "history_beyond_dataset"
    ]

    assert future_result[
        "requires_caution"
    ]

    print("Outdated history caution: PASSED")

    print("\n===== FINAL VERIFICATION =====")

    print("Historical record counts: PASSED")
    print("Feature reconstruction: PASSED")
    print("Timestamp cutoff checks: PASSED")
    print("Missing history handling: PASSED")
    print("Schedule-to-prediction integration: PASSED")
    print("JSON serialization: PASSED")
    print("Model retraining: NOT PERFORMED")
    print("DynamoDB writes: NOT PERFORMED")

    print(
        "\nExecution time:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print(
        "\n===== HISTORICAL FEATURE LOOKUP READY ====="
    )
