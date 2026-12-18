
import boto3
import pandas as pd
from pathlib import Path
from decimal import Decimal
from boto3.dynamodb.conditions import Key

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT = (
    BASE_DIR / "data/processed/dynamodb_train_schedules.csv"
)

TABLE_NAME = "FogMode_TrainSchedules"

# Start with a small test batch.
# Change to None later for the complete dataset.
IMPORT_LIMIT = None

# Connect to DynamoDB Local
dynamodb = boto3.resource(
    "dynamodb",
    endpoint_url="http://localhost:8000",
    region_name="ap-south-1",
    aws_access_key_id="local",
    aws_secret_access_key="local"
)

table = dynamodb.Table(TABLE_NAME)
table.load()

assert table.table_status == "ACTIVE"

# Read prepared railway dataset
df = pd.read_csv(
    INPUT,
    dtype=str,
    keep_default_na=False
)

print("Available records:", len(df))

assert not df.duplicated(
    ["train_number", "station_sequence"]
).any(), "Duplicate primary keys found"

if IMPORT_LIMIT is not None:
    df = df.head(IMPORT_LIMIT)

print("Records selected:", len(df))

# Convert CSV records into DynamoDB items
def convert_record(row):

    item = row.to_dict()

    item["station_sequence"] = int(
        item["station_sequence"]
    )

    item["distance_km"] = Decimal(
        item["distance_km"]
    )

    for field in [
        "is_first_recorded_stop",
        "is_last_recorded_stop"
    ]:
        value = item[field].strip().lower()

        if value not in ("true", "false"):
            raise ValueError(f"Invalid boolean: {field}")

        item[field] = value == "true"

    return item


print("\n===== IMPORT STARTED =====")

count = 0

with table.batch_writer(
    overwrite_by_pkeys=[
        "train_number",
        "station_sequence"
    ]
) as batch:

    for _, row in df.iterrows():

        item = convert_record(row)

        batch.put_item(Item=item)

        count += 1

        if count % 10000 == 0:
            print("Records processed:", count)

print("\n===== IMPORT COMPLETED =====")
print("Records submitted successfully:", count)

# Verify an imported record
sample = convert_record(df.iloc[0])

response = table.get_item(
    Key={
        "train_number": sample["train_number"],
        "station_sequence": sample["station_sequence"]
    },
    ConsistentRead=True
)

assert response.get("Item") == sample, (
    "Imported record verification failed"
)

print("\n===== SAMPLE RECORD VERIFIED =====")
print(response["Item"])

# Test train route query
train_number = sample["train_number"]

response = table.query(
    KeyConditionExpression=Key(
        "train_number"
    ).eq(train_number),
    ConsistentRead=True
)

print("\n===== TRAIN ROUTE QUERY =====")
print("Train number:", train_number)
print("Stops retrieved:", response["Count"])

for item in response["Items"]:
    print(
        item["station_sequence"],
        item["station_code"],
        item["scheduled_arrival"],
        item["scheduled_departure"]
    )

# Test station index query
response = table.query(
    IndexName="StationDepartureIndex",
    KeyConditionExpression=Key(
        "station_code"
    ).eq(sample["station_code"])
)

print("\n===== STATION INDEX QUERY =====")
print("Station:", sample["station_code"])
print("Records retrieved:", response["Count"])

print("\n===== TEST COMPLETED =====")
