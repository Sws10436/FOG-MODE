
import boto3

dynamodb = boto3.resource(
    "dynamodb",
    endpoint_url="http://localhost:8000",
    region_name="ap-south-1",
    aws_access_key_id="local",
    aws_secret_access_key="local"
)

table = dynamodb.Table("FogMode_TrainSchedules")

EXPECTED_COUNT = 186119

total = 0
pages = 0

params = {
    "Select": "COUNT",
    "ConsistentRead": True
}

print("Verifying database records...")

while True:

    response = table.scan(**params)

    total += response["Count"]
    pages += 1

    if "LastEvaluatedKey" not in response:
        break

    params["ExclusiveStartKey"] = response["LastEvaluatedKey"]

print("\n===== DATABASE VERIFICATION =====")

print("Table:", table.name)
print("Expected records:", EXPECTED_COUNT)
print("Actual database records:", total)
print("Pages scanned:", pages)
print("Difference:", total - EXPECTED_COUNT)

if total == EXPECTED_COUNT:
    print("STATUS: VERIFICATION PASSED")
else:
    print("STATUS: RECORD COUNT MISMATCH")

print("\n===== VERIFICATION COMPLETED =====")
