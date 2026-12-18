
import json
import time
import numpy as np
import pandas as pd

from pathlib import Path
from uuid import uuid4

from ml_inference import (
    load_models,
    predict_arrival
)

from historical_feature_lookup import (
    predict_connection_from_schedule
)

from aws.dynamodb.dynamodb_predictions import (
    get_database,
    save_arrival_prediction,
    get_arrival_prediction,
    save_connection_prediction,
    get_connection_prediction,
    verify_table_schema,
    LIVE_TABLE,
    CONNECTION_TABLE
)


BASE_DIR = Path(__file__).resolve().parent

SPLIT_DIR = (
    BASE_DIR / "data" /
    "processed" / "splits"
)

RESULTS_DIR = BASE_DIR / "results"


def run_integration_test():

    start = time.perf_counter()

    print("\n===== DATABASE VERIFICATION =====")

    verify_table_schema(
        LIVE_TABLE,
        "trip_id"
    )

    verify_table_schema(
        CONNECTION_TABLE,
        "connection_id"
    )

    print("\n===== LOADING TRAINED MODELS =====")

    models = load_models()

    print("Model bundles:", len(models))

    arrival_bundle = models["arrival"]
    connection_bundle = models["connection"]

    print("\n===== LOADING TEST SAMPLES =====")

    arrival_sample = pd.read_csv(
        SPLIT_DIR / "arrival_test.csv",
        nrows=1,
        dtype={
            column: str
            for column in arrival_bundle[
                "categorical_features"
            ]
        }
    ).iloc[0]

    connection_sample = pd.read_csv(
        SPLIT_DIR / "connection_test.csv",
        nrows=1,
        dtype={
            column: str
            for column in connection_bundle[
                "categorical_features"
            ]
        }
    ).iloc[0]

    expected_arrival = pd.read_csv(
        RESULTS_DIR /
        "final_arrival_test_predictions.csv",
        nrows=1,
        dtype={
            "train_number": str,
            "station_code": str
        }
    ).iloc[0]

    expected_connection = pd.read_csv(
        RESULTS_DIR /
        "final_connection_test_predictions.csv",
        nrows=1,
        dtype={
            "first_train_number": str,
            "second_train_number": str,
            "station_code": str
        }
    ).iloc[0]

    print("Test samples loaded: PASSED")

    # Verify sample alignment.

    for column in [
        "journey_date",
        "train_number",
        "station_code",
        "previous_delay_min"
    ]:

        assert (
            arrival_sample[column]
            == expected_arrival[column]
        ), column

    for column in [
        "connection_date",
        "first_train_number",
        "second_train_number",
        "station_code",
        "scheduled_connection_gap_min"
    ]:

        assert (
            connection_sample[column]
            == expected_connection[column]
        ), column

    print("Test sample alignment: PASSED")

    suffix = uuid4().hex

    trip_id = "E2E_TEST_TRIP_" + suffix

    connection_id = (
        "E2E_TEST_CONNECTION_" + suffix
    )

    live_table = get_database().Table(
        LIVE_TABLE
    )

    connection_table = get_database().Table(
        CONNECTION_TABLE
    )

    try:

        print(
            "\n===== ARRIVAL END-TO-END TEST ====="
        )

        arrival_features = {
            column: arrival_sample[column]

            for column in arrival_bundle[
                "features"
            ]
        }

        arrival_prediction = predict_arrival(
            arrival_features
        )

        comparisons = {
            "predicted_delay_min":
                "regression_delay_min",

            "p10_delay_min":
                "p10_delay_min",

            "p50_delay_min":
                "p50_delay_min",

            "p90_delay_min":
                "p90_delay_min"
        }

        for output_key, expected_key in (
            comparisons.items()
        ):

            assert np.isclose(
                arrival_prediction[output_key],
                expected_arrival[expected_key],
                atol=0.0001,
                rtol=0
            ), output_key

        print(
            "Arrival model prediction: PASSED"
        )

        print(
            "Saved evaluation comparison: PASSED"
        )

        assert save_arrival_prediction(
            trip_id,
            arrival_prediction,
            is_test=True
        )

        stored_arrival = get_arrival_prediction(
            trip_id
        )

        assert stored_arrival is not None

        assert (
            stored_arrival["prediction"]
            == arrival_prediction
        )

        assert stored_arrival["is_test"] is True

        print("DynamoDB arrival write: PASSED")
        print("DynamoDB arrival read: PASSED")
        print("Arrival round-trip consistency: PASSED")

        print(
            json.dumps(
                stored_arrival,
                indent=4,
                allow_nan=False
            )
        )

        print(
            "\n===== CONNECTION END-TO-END TEST ====="
        )

        scheduled_arrival = (
            pd.Timestamp(
                connection_sample[
                    "prediction_cutoff"
                ]
            )
            + pd.Timedelta(hours=24)
        )

        scheduled_departure = (
            scheduled_arrival
            + pd.Timedelta(
                minutes=float(
                    connection_sample[
                        "scheduled_connection_gap_min"
                    ]
                )
            )
        )

        connection_prediction = (
            predict_connection_from_schedule(
                first_train_number=connection_sample[
                    "first_train_number"
                ],

                second_train_number=connection_sample[
                    "second_train_number"
                ],

                station_code=connection_sample[
                    "station_code"
                ],

                railway_zone=connection_sample[
                    "railway_zone"
                ],

                scheduled_arrival=scheduled_arrival,

                scheduled_departure=scheduled_departure
            )
        )

        assert np.isclose(
            connection_prediction[
                "raw_probability"
            ],
            expected_connection[
                "raw_probability"
            ],
            atol=1e-10,
            rtol=0
        )

        assert np.isclose(
            connection_prediction[
                "missed_connection_probability"
            ],
            expected_connection[
                "calibrated_probability"
            ],
            atol=1e-10,
            rtol=0
        )

        assert (
            int(connection_prediction["risk_flag"])
            == int(expected_connection["predicted_label"])
        )

        cutoff = pd.Timestamp(
            connection_prediction[
                "prediction_cutoff"
            ]
        )

        for key in [
            "first_history_timestamp",
            "second_history_timestamp"
        ]:

            timestamp = connection_prediction[key]

            if timestamp is not None:

                assert pd.Timestamp(timestamp) < cutoff

        print("Historical feature lookup: PASSED")
        print("Historical cutoff checks: PASSED")
        print("Connection model inference: PASSED")
        print("Calibration consistency: PASSED")
        print("Saved evaluation comparison: PASSED")

        assert save_connection_prediction(
            connection_id,
            connection_prediction,
            is_test=True
        )

        stored_connection = (
            get_connection_prediction(
                connection_id
            )
        )

        assert stored_connection is not None

        assert (
            stored_connection["prediction"]
            == connection_prediction
        )

        assert stored_connection["is_test"] is True

        print("DynamoDB connection write: PASSED")
        print("DynamoDB connection read: PASSED")
        print("Connection round-trip consistency: PASSED")

        print(
            json.dumps(
                stored_connection,
                indent=4,
                allow_nan=False
            )
        )

        print(
            "\n===== SAVING INTEGRATION REPORT ====="
        )

        report = {
            "test_type":
                "local_end_to_end_integration",

            "data_type":
                "historical_test_samples",

            "arrival_prediction":
                stored_arrival,

            "connection_prediction":
                stored_connection,

            "prediction_consistency":
                "PASSED",

            "database_round_trip":
                "PASSED",

            "model_retraining":
                False,

            "live_api_used":
                False,

            "aws_cloud_used":
                False
        }

        report_path = (
            RESULTS_DIR /
            "end_to_end_integration_report.json"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                report,
                file,
                indent=4,
                allow_nan=False
            )

        print("Report saved:", report_path)

    finally:

        print(
            "\n===== CLEANING UP TEST RECORDS ====="
        )

        live_table.delete_item(
            Key={"trip_id": trip_id}
        )

        connection_table.delete_item(
            Key={
                "connection_id": connection_id
            }
        )

        assert get_arrival_prediction(
            trip_id
        ) is None

        assert get_connection_prediction(
            connection_id
        ) is None

        print("Test record cleanup: PASSED")

    print("\n===== FINAL VERIFICATION =====")

    print("Model loading: PASSED")
    print("Arrival prediction pipeline: PASSED")
    print("Historical feature reconstruction: PASSED")
    print("Connection prediction pipeline: PASSED")
    print("Probability calibration: PASSED")
    print("Saved evaluation consistency: PASSED")
    print("DynamoDB write/read integration: PASSED")
    print("JSON serialization: PASSED")
    print("Temporary record cleanup: PASSED")
    print("Model retraining: NOT PERFORMED")
    print("Live API integration: NOT PERFORMED")
    print("AWS cloud deployment: NOT PERFORMED")

    print(
        "\nExecution time:",
        round(time.perf_counter() - start, 2),
        "seconds"
    )

    print(
        "\n===== END-TO-END INTEGRATION COMPLETED ====="
    )


if __name__ == "__main__":

    run_integration_test()
