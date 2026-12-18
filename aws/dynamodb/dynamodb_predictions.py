
import boto3
import json
import math

from decimal import Decimal
from datetime import datetime, timezone
from functools import lru_cache
from uuid import uuid4


ENDPOINT_URL = "http://localhost:8000"
REGION = "ap-south-1"

LIVE_TABLE = "FogMode_TrainLiveStatus"
CONNECTION_TABLE = "FogMode_Connections"


@lru_cache(maxsize=1)
def get_database():

    return boto3.resource(
        "dynamodb",
        endpoint_url=ENDPOINT_URL,
        region_name=REGION,
        aws_access_key_id="local",
        aws_secret_access_key="local"
    )


def to_dynamodb(value):

    # DynamoDB does not accept Python floats.

    if isinstance(value, float):

        if not math.isfinite(value):

            raise ValueError(
                "Non-finite numerical value"
            )

        return Decimal(str(value))

    if isinstance(value, dict):

        return {
            key: to_dynamodb(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            to_dynamodb(item)
            for item in value
        ]

    return value


def from_dynamodb(value):

    if isinstance(value, Decimal):

        if value == value.to_integral_value():

            return int(value)

        return float(value)

    if isinstance(value, dict):

        return {
            key: from_dynamodb(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            from_dynamodb(item)
            for item in value
        ]

    return value


def utc_timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def validate_id(value):

    if (
        not isinstance(value, str)
        or not value.strip()
    ):

        raise ValueError(
            "Identifier must be a nonempty string"
        )


def verify_table_schema(table_name, key_name):

    table = get_database().Table(table_name)

    table.load()

    expected_schema = [
        {
            "AttributeName": key_name,
            "KeyType": "HASH"
        }
    ]

    assert table.table_status == "ACTIVE"

    assert table.key_schema == expected_schema

    attribute_types = {
        item["AttributeName"]:
        item["AttributeType"]

        for item in table.attribute_definitions
    }

    assert attribute_types[key_name] == "S"

    print(
        table_name,
        "| Status:", table.table_status,
        "| Partition key:", key_name,
        "| Schema: PASSED"
    )


def save_arrival_prediction(
    trip_id,
    prediction,
    is_test=False
):

    validate_id(trip_id)

    if prediction.get(
        "prediction_type"
    ) != "arrival_delay":

        raise ValueError(
            "Invalid arrival prediction"
        )

    p10 = prediction["p10_delay_min"]
    p50 = prediction["p50_delay_min"]
    p90 = prediction["p90_delay_min"]

    if not 0 <= p10 <= p50 <= p90:

        raise ValueError(
            "Invalid quantile ordering"
        )

    item = {
        "trip_id": trip_id,
        "prediction": prediction,
        "updated_at": utc_timestamp(),
        "is_test": bool(is_test),
        "schema_version": "1.0"
    }

    table = get_database().Table(
        LIVE_TABLE
    )

    response = table.update_item(
        Key={"trip_id": trip_id},

        UpdateExpression=(
            "SET #prediction = :prediction, "
            "updated_at = :updated_at, "
            "is_test = :is_test, "
            "schema_version = :version"
        ),

        ExpressionAttributeNames={
            "#prediction": "prediction"
        },

        ExpressionAttributeValues={
            ":prediction": to_dynamodb(
                item["prediction"]
            ),

            ":updated_at": item["updated_at"],

            ":is_test": item["is_test"],

            ":version": item["schema_version"]
        }
    )

    return (
        response["ResponseMetadata"]
        ["HTTPStatusCode"] == 200
    )


def get_arrival_prediction(trip_id):

    validate_id(trip_id)

    table = get_database().Table(
        LIVE_TABLE
    )

    response = table.get_item(
        Key={"trip_id": trip_id},
        ConsistentRead=True
    )

    item = response.get("Item")

    if item is None:

        return None

    return from_dynamodb(item)


def save_connection_prediction(
    connection_id,
    prediction,
    is_test=False
):

    validate_id(connection_id)

    if prediction.get(
        "prediction_type"
    ) != "connection_risk":

        raise ValueError(
            "Invalid connection prediction"
        )

    probability = prediction[
        "missed_connection_probability"
    ]

    threshold = prediction[
        "classification_threshold"
    ]

    if not 0 <= probability <= 1:

        raise ValueError(
            "Probability outside valid range"
        )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid classification threshold"
        )

    if prediction["risk_flag"] != (
        probability >= threshold
    ):

        raise ValueError(
            "Inconsistent risk flag"
        )

    table = get_database().Table(
        CONNECTION_TABLE
    )

    response = table.update_item(
        Key={
            "connection_id": connection_id
        },

        UpdateExpression=(
            "SET #prediction = :prediction, "
            "updated_at = :updated_at, "
            "is_test = :is_test, "
            "schema_version = :version"
        ),

        ExpressionAttributeNames={
            "#prediction": "prediction"
        },

        ExpressionAttributeValues={
            ":prediction": to_dynamodb(
                prediction
            ),

            ":updated_at": utc_timestamp(),

            ":is_test": bool(is_test),

            ":version": "1.0"
        }
    )

    return (
        response["ResponseMetadata"]
        ["HTTPStatusCode"] == 200
    )


def get_connection_prediction(connection_id):

    validate_id(connection_id)

    table = get_database().Table(
        CONNECTION_TABLE
    )

    response = table.get_item(
        Key={
            "connection_id": connection_id
        },
        ConsistentRead=True
    )

    item = response.get("Item")

    if item is None:

        return None

    return from_dynamodb(item)


if __name__ == "__main__":

    print("\n===== DATABASE SCHEMA CHECK =====")

    verify_table_schema(
        LIVE_TABLE,
        "trip_id"
    )

    verify_table_schema(
        CONNECTION_TABLE,
        "connection_id"
    )

    # Synthetic fixtures for database testing.
    # These are not live train predictions.

    arrival_sample = {
        "prediction_type": "arrival_delay",
        "train_number": "01023",
        "station_code": "SSV",
        "predicted_delay_min": 9.8651,
        "p10_delay_min": 1.5182,
        "p50_delay_min": 10.4092,
        "p90_delay_min": 15.5072,
        "requires_caution": False
    }

    connection_sample = {
        "prediction_type": "connection_risk",
        "first_train_number": "12191",
        "second_train_number": "12485",
        "station_code": "BINA",
        "missed_connection_probability":
            0.047981098149933836,
        "classification_threshold":
            0.19281450286351903,
        "risk_flag": False,
        "requires_caution": False
    }

    test_suffix = uuid4().hex

    trip_id = "TEST_TRIP_" + test_suffix

    connection_id = (
        "TEST_CONNECTION_" + test_suffix
    )

    live_table = get_database().Table(
        LIVE_TABLE
    )

    connection_table = get_database().Table(
        CONNECTION_TABLE
    )

    try:

        print(
            "\n===== ARRIVAL WRITE/READ TEST ====="
        )

        assert save_arrival_prediction(
            trip_id,
            arrival_sample,
            is_test=True
        )

        arrival_record = get_arrival_prediction(
            trip_id
        )

        assert arrival_record is not None

        assert (
            arrival_record["prediction"]
            == arrival_sample
        )

        assert arrival_record["is_test"] is True

        print(
            json.dumps(
                arrival_record,
                indent=4,
                allow_nan=False
            )
        )

        print("Arrival write: PASSED")
        print("Arrival read: PASSED")
        print("Arrival data consistency: PASSED")

        print(
            "\n===== CONNECTION WRITE/READ TEST ====="
        )

        assert save_connection_prediction(
            connection_id,
            connection_sample,
            is_test=True
        )

        connection_record = (
            get_connection_prediction(
                connection_id
            )
        )

        assert connection_record is not None

        assert (
            connection_record["prediction"]
            == connection_sample
        )

        assert connection_record["is_test"] is True

        print(
            json.dumps(
                connection_record,
                indent=4,
                allow_nan=False
            )
        )

        print("Connection write: PASSED")
        print("Connection read: PASSED")
        print("Connection data consistency: PASSED")

        print(
            "\n===== PREDICTION UPDATE TEST ====="
        )

        updated_sample = arrival_sample.copy()

        updated_sample[
            "predicted_delay_min"
        ] = 12.5

        assert save_arrival_prediction(
            trip_id,
            updated_sample,
            is_test=True
        )

        updated_record = (
            get_arrival_prediction(trip_id)
        )

        assert (
            updated_record["prediction"]
            == updated_sample
        )

        print("Latest prediction update: PASSED")

        print(
            "\n===== UNKNOWN IDENTIFIER TEST ====="
        )

        assert get_arrival_prediction(
            "NONEXISTENT_" + test_suffix
        ) is None

        assert get_connection_prediction(
            "NONEXISTENT_" + test_suffix
        ) is None

        print("Missing record handling: PASSED")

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

    print("Database schemas: PASSED")
    print("Arrival storage: PASSED")
    print("Connection storage: PASSED")
    print("Decimal conversion: PASSED")
    print("Prediction updates: PASSED")
    print("JSON serialization: PASSED")
    print("Test record cleanup: PASSED")
    print("Timetable table modified: NO")
    print("Model retraining: NOT PERFORMED")

    print(
        "\n===== DYNAMODB PREDICTION STORAGE READY ====="
    )
