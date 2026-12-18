
import boto3

# Connect to DynamoDB Local
dynamodb = boto3.resource(
    "dynamodb",
    endpoint_url="http://localhost:8000",
    region_name="ap-south-1",
    aws_access_key_id="local",
    aws_secret_access_key="local"
)

TABLES = [
    {
        "name": "FogMode_TrainLiveStatus",
        "partition_key": "trip_id"
    },
    {
        "name": "FogMode_Connections",
        "partition_key": "connection_id"
    }
]

existing_tables = {
    table.name for table in dynamodb.tables.all()
}

print("===== CREATING PREDICTION TABLES =====")

for config in TABLES:

    name = config["name"]
    key = config["partition_key"]

    if name in existing_tables:

        print(f"\nTable already exists: {name}")
        table = dynamodb.Table(name)

    else:

        table = dynamodb.create_table(
            TableName=name,
            KeySchema=[
                {
                    "AttributeName": key,
                    "KeyType": "HASH"
                }
            ],
            AttributeDefinitions=[
                {
                    "AttributeName": key,
                    "AttributeType": "S"
                }
            ],
            BillingMode="PAY_PER_REQUEST"
        )

        table.wait_until_exists()

        print(f"\nTable created: {name}")

    table.reload()

    expected_schema = [
        {
            "AttributeName": key,
            "KeyType": "HASH"
        }
    ]

    assert table.key_schema == expected_schema, (
        f"Incorrect key schema for {name}"
    )

    assert table.attribute_definitions == [
        {
            "AttributeName": key,
            "AttributeType": "S"
        }
    ], f"Incorrect key type for {name}"

    assert table.table_status == "ACTIVE"

    print("Status:", table.table_status)
    print("Primary key:", table.key_schema)
    print("Item count:", table.item_count)

print("\n===== ALL AVAILABLE TABLES =====")

for table in sorted(
    dynamodb.tables.all(),
    key=lambda t: t.name
):
    print(table.name)

print("\n===== SETUP COMPLETED =====")
