# FOG MODE — Backend Integration and ML Handover

**Version:** 1.0  
**Handover date:** 18 December 2026  
**Implementation status:** Locally validated research prototype  
**Database environment:** DynamoDB Local

## 1. Handover Objective

The ML component of FOG MODE provides trained railway prediction models, historical feature retrieval, calibrated connection risk estimation and DynamoDB prediction storage.

The backend team can integrate these components without retraining the models or independently reconstructing the historical connection features.

## 2. Required Runtime Files

### Python Modules

- `ml_inference.py`
- `historical_feature_lookup.py`
- `aws/dynamodb/dynamodb_predictions.py`
- `requirements.txt`

### Trained Model Bundles

Located inside `models/`:

- `arrival_lightgbm_regressor.joblib`
- `arrival_lightgbm_quantiles.joblib`
- `connection_lightgbm_classifier.joblib`
- `connection_calibration.joblib`

All four bundles must be available because the inference engine loads them together.

The older `fog_mode_models.joblib` prototype is not required.

Only load trusted model artifacts because Joblib deserialization can execute code.

### Historical Data

Located inside `data/processed/`:

- `historical_arrival_statistics.csv`
- `historical_departure_statistics.csv`
- `dynamodb_train_schedules.csv`

The historical statistics files are loaded and cached within each Python process.

## 3. Environment Setup

Use Python 3.13.7 to match the development environment.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

The existing development environment passed dependency consistency checks.

Fresh installation on the deployment platform must be verified independently.

## 4. Pre-booking Connection Risk Prediction

### Recommended Entry Point

```python
from historical_feature_lookup import (
    predict_connection_from_schedule
)
```

### Input Contract

| Parameter | Type | Description |
|---|---|---|
| first_train_number | String | Incoming train identifier |
| second_train_number | String | Connecting train identifier |
| station_code | String | Interchange station |
| railway_zone | String | Railway zone code |
| scheduled_arrival | String or datetime | Incoming train scheduled arrival |
| scheduled_departure | String or datetime | Connecting train scheduled departure |

Train identifiers must remain strings to preserve leading zeros.

Timestamps must include the correct calendar date, including overnight connections.

Timezone-naive timestamps are interpreted as Indian local time. Timezone-aware inputs are converted to Asia/Kolkata.

### Example

The following historical test case was successfully verified during end-to-end integration.

```python
result = predict_connection_from_schedule(
    first_train_number="12191",
    second_train_number="12485",
    station_code="BINA",
    railway_zone="WCR",
    scheduled_arrival="2024-09-27 00:00:00",
    scheduled_departure="2024-09-27 02:18:00"
)

print(result)
```

The railway zone must match the authoritative station mapping. The example zone should be checked against the supplied dataset before reproducing the exact prediction.

### Verified Output Fields

The following values were obtained from the held-out historical integration sample. This is an abbreviated output.

```json
{
    "prediction_type": "connection_risk",
    "first_train_number": "12191",
    "second_train_number": "12485",
    "station_code": "BINA",
    "raw_probability": 0.0345990828037987,
    "missed_connection_probability": 0.047981098149933836,
    "missed_connection_risk_pct": 4.7981,
    "classification_threshold": 0.19281450286351903,
    "risk_flag": false,
    "calibration_method": "sigmoid",
    "required_transfer_min": 10,
    "prediction_advance_hours": 24,
    "first_history_count": 15,
    "second_history_count": 5,
    "limited_history": false,
    "requires_caution": false,
    "caution_reasons": [],
    "history_beyond_dataset": false,
    "target_type": "transfer_infeasibility_proxy"
}
```

### Internal Processing

The function automatically:

1. Validates the supplied connection schedule.
2. Calculates the scheduled connection gap.
3. Establishes a prediction cutoff 24 hours before the interchange arrival.
4. Retrieves historical arrival and departure statistics preceding the cutoff.
5. Constructs all 18 connection model features.
6. Executes the LightGBM classifier.
7. Applies sigmoid probability calibration.
8. Applies the experimental classification threshold.
9. Returns JSON-compatible predictions and caution indicators.

### Supported Prediction Conditions

- Scheduled connection gap: 15–180 minutes.
- Required transfer time: 10 minutes.
- Prediction horizon: 24 hours before interchange arrival.
- Incoming and connecting trains must have different identifiers.

These conditions reflect the model training design and are not official railway transfer rules.

The function does not support arbitrary booking horizons or real-time connection probability updates without further validation.

## 5. Arrival Delay and Quantile Prediction

### Entry Point

```python
from ml_inference import predict_arrival
```

### Required Input Features

| Feature | Type | Description |
|---|---|---|
| train_number | String | Train identifier |
| station_code | String | Target station |
| previous_station_code | String | Immediately preceding station |
| railway_zone | String | Target station railway zone |
| station_sequence | Integer | Target station route sequence |
| distance_km | Number | Cumulative route distance |
| segment_distance_km | Number | Distance from preceding station |
| scheduled_segment_min | Number | Scheduled travel time between stations |
| previous_delay_min | Number | Reported preceding station departure delay |
| previous_departure_hour | Integer | Scheduled preceding departure hour, 0–23 |
| scheduled_hour | Integer | Scheduled target arrival hour, 0–23 |
| weekday | Integer | Monday = 0, Sunday = 6 |
| is_weekend | Integer | 0 or 1 |

### Example Input

The following feature values are illustrative and are not a verified live railway observation.

```python
features = {
    "train_number": "01023",
    "station_code": "SSV",
    "previous_station_code": "EXAMPLE",
    "railway_zone": "UNKNOWN",
    "station_sequence": 5,
    "distance_km": 150.0,
    "segment_distance_km": 25.0,
    "scheduled_segment_min": 30.0,
    "previous_delay_min": 10.0,
    "previous_departure_hour": 9,
    "scheduled_hour": 10,
    "weekday": 4,
    "is_weekend": 0
}

result = predict_arrival(features)
```

The backend must replace illustrative values with validated route and observation data.

The model was trained using consecutive station observations. GPS coordinates, train speed and arbitrary intermediate locations are not supported inputs.

### Verified Historical Test Output

```json
{
    "prediction_type": "arrival_delay",
    "train_number": "01023",
    "station_code": "SSV",
    "predicted_delay_min": 9.8651,
    "p10_delay_min": 1.5182,
    "p50_delay_min": 10.4092,
    "p90_delay_min": 15.5072,
    "prediction_interval_width_min": 13.989,
    "nominal_interval_coverage": 0.8,
    "quantile_ordering_applied": false,
    "has_unseen_category": false,
    "unseen_categories": [],
    "requires_caution": false
}
```

This output corresponds to the actual held-out integration sample, not the illustrative feature dictionary above.

### Output Interpretation

- `predicted_delay_min`: Point prediction of arrival delay.
- `p10_delay_min`: Lower predicted delay quantile.
- `p50_delay_min`: Median predicted delay.
- `p90_delay_min`: Upper predicted delay quantile.
- `prediction_interval_width_min`: Difference between P90 and P10.
- `requires_caution`: Indicates detected unseen categorical inputs.

To estimate arrival timestamps, add the predicted delay values to the scheduled arrival timestamp.

The P10–P90 interval has nominal coverage of 80%. Observed held-out coverage was 78.54%. It is not a guaranteed arrival range.

## 6. DynamoDB Database Integration

### Database Configuration

| Setting | Value |
|---|---|
| Environment | DynamoDB Local |
| Endpoint | http://localhost:8000 |
| Region | ap-south-1 |
| Local access key | local |
| Local secret key | local |

These placeholder credentials must not be used for AWS cloud deployment.

### Table Schemas

| Table | Partition key | Sort key |
|---|---|---|
| FogMode_TrainSchedules | train_number (String) | station_sequence (Number) |
| FogMode_TrainLiveStatus | trip_id (String) | None |
| FogMode_Connections | connection_id (String) | None |

### Timetable Secondary Index

Table: `FogMode_TrainSchedules`

Index name: `StationDepartureIndex`

Partition key: `station_code`

Sort key: `station_departure_key`

Sort key format:

`scheduled_departure#train_number#station_sequence`

The station sequence is zero-padded to four digits.

The timetable contains 186,119 imported records. It is based on a supplementary 2017 dataset and must not be treated as an authoritative current operating timetable.

## 7. Prediction Storage Functions

### Import Functions

```python
from aws.dynamodb.dynamodb_predictions import (
    save_arrival_prediction,
    get_arrival_prediction,
    save_connection_prediction,
    get_connection_prediction
)
```

### Store Arrival Prediction

```python
success = save_arrival_prediction(
    trip_id="EXAMPLE_TRIP_ID",
    prediction=arrival_result,
    is_test=True
)
```

### Retrieve Arrival Prediction

```python
record = get_arrival_prediction(
    "EXAMPLE_TRIP_ID"
)
```

### Store Connection Prediction

```python
success = save_connection_prediction(
    connection_id="EXAMPLE_CONNECTION_ID",
    prediction=connection_result,
    is_test=True
)
```

### Retrieve Connection Prediction

```python
record = get_connection_prediction(
    "EXAMPLE_CONNECTION_ID"
)
```

The variables `arrival_result` and `connection_result` must contain the corresponding inference function outputs.

Use `is_test=True` for development and test records. Operational records require an agreed production integration policy.

### Stored Record Structure

```json
{
    "trip_id": "EXAMPLE_TRIP_ID",
    "prediction": {},
    "updated_at": "UTC_ISO_TIMESTAMP",
    "schema_version": "1.0",
    "is_test": true
}
```

Connection records use `connection_id` instead of `trip_id`.

The prediction object contains the full inference output.

The storage functions handle Python float-to-Decimal conversion for DynamoDB compatibility.

Read functions return `None` when a record does not exist.

### Storage Behaviour

- Latest-state prediction storage.
- Updates replace the nested prediction object.
- Other existing top-level attributes are preserved by the update expression.
- UTC storage timestamps.
- Consistent reads.
- JSON-compatible returned records.
- No automatic prediction history retention.

The backend must define stable trip and connection identifiers that distinguish different service dates and passenger connections.

Concurrent and out-of-order prediction updates are not currently protected against stale writes.

## 8. Risk Flags and Caution Indicators

The experimental classification threshold is:

`0.19281450286351903`

A risk flag is generated when the calibrated probability is greater than or equal to this threshold.

This threshold was selected using maximum F1 score on a validation selection period.

It is not an official operational alert threshold.

### Caution Reasons

| Reason | Meaning |
|---|---|
| unseen_category | One or more categorical inputs were absent from model training |
| limited_historical_observations | At least one train has fewer than five matching historical observations |
| historical_dataset_not_current | Prediction cutoff extends beyond the available historical dataset coverage |

The historical freshness indicator is added by `predict_connection_from_schedule()`.

A false caution indicator does not guarantee prediction accuracy.

The backend should expose relevant uncertainty and caution information to users rather than treating risk flags as guaranteed outcomes.

## 9. Recommended Backend Integration Flow

### Pre-booking Prediction

1. Receive the proposed passenger connection.
2. Obtain validated train schedules.
3. Identify the interchange station and railway zone.
4. Call `predict_connection_from_schedule()`.
5. Store the result using `save_connection_prediction()`.
6. Return the risk estimate and caution indicators to the frontend.

### Real-time Arrival Prediction

1. Receive a validated preceding station observation.
2. Obtain target station route and schedule information.
3. Construct the 13 required arrival features.
4. Call `predict_arrival()`.
5. Store the result using `save_arrival_prediction()`.
6. Return predicted arrival delay and quantiles.

### Adaptive Alerts

The backend team is responsible for implementing alert policies using available arrival predictions, connection schedules, uncertainty and transfer requirements.

The three arrival quantiles alone do not provide an exact real-time missed-connection probability.

### Alternative Train Selection

The backend team is responsible for identifying feasible alternatives using current schedules, operating dates, transfer requirements and availability information.

The supplementary timetable database may assist candidate discovery but does not establish current train operation or seat availability.

## 10. Proposed AWS Integration

The following is a proposed architecture, not an implemented cloud deployment:

- AWS Lambda: Prediction execution or inference service invocation.
- Amazon EventBridge: Scheduled or event-driven prediction triggers.
- Amazon DynamoDB: Prediction and timetable storage.
- Amazon SNS: Notification delivery.
- Backend API: Communication with frontend applications.

The backend team must determine whether Lambda or another inference hosting service is suitable for the model sizes, dependencies, memory requirements and initialization latency.

The four required model bundles occupy approximately 98 MiB before including historical data and Python dependencies.

Cloud integration requires appropriate IAM permissions, deployment packaging, environment configuration and platform compatibility testing.

## 11. Verification Commands

With DynamoDB Local running:

```powershell
python ml_inference.py
python historical_feature_lookup.py
python aws/dynamodb/dynamodb_predictions.py
python test_end_to_end.py
```

The historical lookup test requires:

- `data/processed/connection_prediction_features.csv`
- `data/processed/splits/connection_test.csv`

The end-to-end test additionally requires:

- `data/processed/splits/arrival_test.csv`
- `results/final_arrival_test_predictions.csv`
- `results/final_connection_test_predictions.csv`

These evaluation files are required for reproducing the supplied tests, not ordinary prediction execution.

### Verified Local Integration Results

- Model loading: Passed.
- Arrival prediction: Passed.
- Historical feature reconstruction: Passed.
- Connection inference: Passed.
- Probability calibration: Passed.
- Saved evaluation consistency: Passed.
- DynamoDB write/read integration: Passed.
- JSON serialization: Passed.
- Temporary test record cleanup: Passed.

The final integration test completed in 5.95 seconds on the development machine.

Integration report:

`results/end_to_end_integration_report.json`

The integration test verifies one historical sample per prediction pipeline. Historical feature reconstruction was separately verified against 400 samples.

## 12. Known Limitations

- AWS cloud access and deployment remain unverified.
- No live railway API has been integrated.
- Historical observations originate from September 2024.
- Winter fog performance has not been independently evaluated.
- The timetable dataset originates from 2017.
- Connection labels are constructed transfer infeasibility proxies, not observed passenger outcomes.
- Cancellations and actual passenger boarding outcomes are not modeled.
- Historical timestamp checks do not establish real-world data publication times.
- Retrospective data-quality filtering may introduce selection bias.
- Connection recall is approximately 47.84% at the selected threshold.
- Risk estimates for unseen categories are substantially less reliable.
- Historical statistics are static and require updating.
- Production concurrency, authentication and stale-write protection are not implemented.
- Dataset redistribution permissions require verification.

## 13. Responsibility Boundary

### Completed by the ML Team

- Dataset preparation and validation.
- Feature engineering.
- Model training and evaluation.
- Arrival quantile prediction.
- Connection probability calibration.
- Callable inference functions.
- Historical feature lookup.
- DynamoDB Local table setup.
- Timetable import and count verification.
- Prediction read/write functions.
- Local end-to-end integration testing.
- Technical handover documentation.

### Remaining Backend Responsibilities

- Live railway data ingestion.
- API endpoint development.
- Real-time arrival feature construction.
- Production trip and connection identifier management.
- AWS cloud deployment and IAM configuration.
- Lambda and EventBridge integration.
- SNS notification delivery.
- Adaptive alert policies.
- Alternative train selection.
- Historical data refresh strategy.
- Frontend connectivity.
- Production monitoring and operational validation.

## 14. Handover Status

The ML prediction pipeline and DynamoDB Local integration have been successfully implemented and tested within the agreed local development scope.

The implementation is ready for backend integration and further operational validation.

No additional model training is required for the current handover.

Production deployment readiness must be established separately by the project team.