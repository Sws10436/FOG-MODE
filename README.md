# FOG MODE — Intelligent Railway Connection Risk Prediction

## Project Overview

FOG MODE is a machine-learning-based railway decision-support system designed to estimate train arrival delays, quantify arrival uncertainty and assess the risk of missed railway connections.

The current implementation uses historical Indian railway observations and LightGBM models. The ML prediction pipeline and DynamoDB Local integration have been successfully tested.

## Implemented Features

- Historical missed-connection risk estimation.
- Station-based train arrival delay prediction.
- P10, P50 and P90 arrival delay quantile prediction.
- Calibrated connection risk probabilities.
- Historical delay statistics retrieval.
- Unseen category and insufficient history handling.
- Outdated historical data caution indicators.
- DynamoDB prediction storage and retrieval.
- End-to-end local integration testing.

## Technology Stack

- Python 3.13.7
- LightGBM 4.7.0
- Scikit-learn 1.10.0
- Pandas 3.1.2
- NumPy 2.5.5
- Joblib 1.6.0
- Boto3 1.45.3
- DynamoDB Local

## Dataset Summary

| Dataset | Records |
|---|---:|
| Original historical delay observations | 1,282,325 |
| Prepared arrival prediction samples | 1,109,583 |
| Constructed historical connection pairs | 1,954,278 |
| Historical arrival statistics | 718,279 |
| Historical departure statistics | 708,696 |
| DynamoDB timetable records | 186,119 |

Historical delay observations originate from the September 2024 Indian railway dataset associated with the RSTGCN research repository.

Dataset source: https://github.com/KoyenaChowdhury/RSTGCN/

The timetable database uses a supplementary 2017 railway timetable dataset.

Dataset redistribution permissions must be verified before external distribution.

## Model Architecture

The system contains five trained LightGBM models:

1. Arrival delay regression model.
2. P10 quantile regression model.
3. P50 quantile regression model.
4. P90 quantile regression model.
5. Binary connection risk classification model.

A sigmoid probability calibrator is applied to the connection classifier output.

## Held-Out Test Performance

| Metric | Result |
|---|---:|
| Arrival regression MAE | 7.48 minutes |
| Arrival regression RMSE | 27.81 minutes |
| Arrival regression R² | 0.8604 |
| MAE improvement over persistence baseline | 24.57% |
| P10–P90 empirical interval coverage | 78.54% |
| Connection classifier ROC-AUC | 0.8452 |
| Connection classifier average precision | 0.3599 |
| Calibrated connection Brier score | 0.0592 |
| Connection classification precision | 34.03% |
| Connection classification recall | 47.84% |
| Connection classification F1 score | 0.3977 |

Arrival evaluation used 184,871 held-out samples. Connection evaluation used 277,561 held-out constructed connection pairs.

## Environment Setup

Create a new Python virtual environment from the project root:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Verify dependencies:

```powershell
python -m pip check
```

Use Python 3.13.7 to match the development environment. Do not copy an existing virtual environment between computers.

## DynamoDB Local Setup

Ensure Java and DynamoDB Local are installed.

From the project root:

```powershell
cd aws/dynamodb/local
java "-Djava.library.path=./DynamoDBLocal_lib" -jar DynamoDBLocal.jar -sharedDb
```

Keep the database server running.

In a separate terminal, return to the project root and activate the Python virtual environment.

For a new local database, initialize the required tables and import the timetable:

```powershell
python aws/dynamodb/create_tables.py
python aws/dynamodb/create_prediction_tables.py
python aws/dynamodb/import_schedules.py
python aws/dynamodb/verify_database.py
```

The database endpoint is http://localhost:8000.

The configured region is ap-south-1. Local placeholder credentials are used exclusively for DynamoDB Local.

## Database Tables

| Table | Partition key | Sort key |
|---|---|---|
| FogMode_TrainSchedules | train_number | station_sequence |
| FogMode_TrainLiveStatus | trip_id | None |
| FogMode_Connections | connection_id | None |

The timetable table also contains the StationDepartureIndex global secondary index.

## Testing

Run the following commands from the project root:

```powershell
python ml_inference.py
python historical_feature_lookup.py
python aws/dynamodb/dynamodb_predictions.py
python test_end_to_end.py
```

The end-to-end test requires the trained model bundles, historical statistics files, held-out test datasets, saved evaluation predictions and running DynamoDB Local tables.

The integration report is generated at:

`results/end_to_end_integration_report.json`

## Implementation Status

- ML model training: Completed.
- Model evaluation: Completed.
- ML inference engine: Completed.
- Historical feature lookup: Completed.
- DynamoDB Local integration: Completed.
- Local end-to-end testing: Passed.
- Live railway API integration: Pending backend implementation.
- AWS cloud deployment: Pending backend implementation.

## Known Limitations

- Historical observations are limited to September 2024 service dates.
- Winter fog performance has not been independently validated.
- Connection labels represent constructed transfer infeasibility rather than observed passenger outcomes.
- The connection model assumes a 10-minute transfer requirement and a scheduled connection gap of 15–180 minutes.
- Pre-booking prediction features use a cutoff 24 hours before the interchange arrival.
- The connection classifier may underestimate risk for unseen train categories.
- Historical data is static and requires updating before reliable operational use.
- The selected classification threshold is experimental.
- The P10–P90 interval is not a guaranteed prediction range.
- AWS cloud deployment, production concurrency and live data integration have not been validated.

## Responsibility Boundary

The ML development component provides trained models, inference functions, historical feature retrieval, evaluation reports and DynamoDB Local integration.

The backend team is responsible for live railway data ingestion, API endpoints, AWS Lambda, EventBridge, SNS, alert orchestration, alternative train selection, production database configuration and frontend connectivity.

This implementation is a locally validated research prototype, not a production-certified railway prediction service.