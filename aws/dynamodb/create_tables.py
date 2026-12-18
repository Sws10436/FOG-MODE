
import boto3

# Connect to DynamoDB Local
dynamodb = boto3.resource(
    "dynamodb",
    endpoint_url="http://localhost:8000",
    region_name="ap-south-1",
    aws_access_key_id="local",
    aws_secret_access_key="local"
)

TABLE_NAME = "FogMode_TrainSchedules"

existing_tables = [
    table.name for table in dynamodb.tables.all()
]

if TABLE_NAME in existing_tables:
    print(f"Table already exists: {TABLE_NAME}")
    table = dynamodb.Table(TABLE_NAME)

else:
    table = dynamodb.create_table(
        TableName=TABLE_NAME,

        KeySchema=[
            {
                "AttributeName": "train_number",
                "KeyType": "HASH"
            },
            {
                "AttributeName": "station_sequence",
                "KeyType": "RANGE"
            }
        ],

        AttributeDefinitions=[
            {
                "AttributeName": "train_number",
                "AttributeType": "S"
            },
            {
                "AttributeName": "station_sequence",
                "AttributeType": "N"
            },
            {
                "AttributeName": "station_code",
                "AttributeType": "S"
            },
            {
                "AttributeName": "station_departure_key",
                "AttributeType": "S"
            }
        ],

        GlobalSecondaryIndexes=[
            {
                "IndexName": "StationDepartureIndex",
                "KeySchema": [
                    {
                        "AttributeName": "station_code",
                        "KeyType": "HASH"
                    },
                    {
                        "AttributeName": "station_departure_key",
                        "KeyType": "RANGE"
                    }
                ],
                "Projection": {
                    "ProjectionType": "ALL"
                }
            }
        ],

        BillingMode="PAY_PER_REQUEST"
    )

    table.wait_until_exists()
    print(f"Table created: {TABLE_NAME}")

table.reload()

print("\n===== DYNAMODB TABLE DETAILS =====")
print("Table name:", table.name)
print("Table status:", table.table_status)
print("Item count:", table.item_count)
print("Primary key:", table.key_schema)

print("\n===== SECONDARY INDEXES =====")

for index in table.global_secondary_indexes or []:
    print("Index name:", index["IndexName"])
    print("Index status:", index["IndexStatus"])

print("\n===== SETUP COMPLETED =====")
