# FOG MODE — Machine Learning Development and Evaluation Report

**Version:** 1.0  
**Date:** 18 December 2026  
**Implementation:** Locally validated ML research prototype

## 1. Executive Summary

FOG MODE is a machine-learning-based railway decision-support system developed to predict train arrival delays, quantify arrival uncertainty and estimate railway connection risk.

The implementation consists of five trained LightGBM models, a probability calibrator, historical feature retrieval functions and DynamoDB Local integration.

The arrival regression model achieved a held-out mean absolute error of 7.48 minutes, representing a 24.57% improvement over the persistence baseline.

The connection risk classifier achieved a held-out ROC-AUC of 0.8452.

Both prediction pipelines successfully passed local end-to-end integration testing.

## 2. Project Objectives

- Predict train arrival delays using preceding station observations.
- Estimate arrival uncertainty using P10, P50 and P90 quantiles.
- Estimate historical connection risk before the interchange.
- Retrieve historical delay statistics automatically.
- Provide calibrated connection risk probabilities.
- Store and retrieve prediction results through DynamoDB.
- Deliver reusable ML components to the backend development team.

## 3. Dataset Sources

The project uses historical Indian railway data associated with the RSTGCN research repository.

Source: https://github.com/KoyenaChowdhury/RSTGCN/

### Raw Datasets

| Dataset | Purpose |
|---|---|
| train_routes_delays_Sep2024.csv | Primary historical delay observations |
| train_delays_Sep2024.json | Cross-validation of historical records |
| train_routes_Sep2024.csv | Station sequences, distances and schedules |
| stations_zones_mapping.json | Railway zone information |
| IRN_edges.csv | Railway network topology inspection |
| Train_details_22122017.csv | Supplementary timetable database |

The railway network edge dataset was inspected but was not used as an input to the final trained models.

The JSON and CSV delay datasets contain overlapping observations and were not concatenated into a larger training dataset.

Dataset redistribution permissions remain subject to verification.

## 4. Data Preparation and Validation

### Dataset Summary

| Parameter | Count |
|---|---:|
| Historical delay observations | 1,282,325 |
| Historical trains | 3,892 |
| Historical stations | 4,736 |
| Prepared arrival prediction samples | 1,109,583 |
| Constructed connection pairs | 1,954,278 |
| Historical arrival statistics records | 718,279 |
| Historical departure statistics records | 708,696 |
| Cleaned supplementary timetable records | 186,119 |

### Data Quality Checks

The preprocessing pipeline included:

- Missing value inspection.
- Duplicate record detection.
- Train identifier preservation.
- Route and station matching.
- Station sequence validation.
- Scheduled and reported clock consistency checks.
- Extreme delay identification.
- Overnight journey timestamp reconstruction.
- Event ordering validation.
- Ambiguous route exclusion from relevant training datasets.
- Chronological dataset splitting.

Arrival and departure delay values were identical throughout the supplied historical delay dataset. Consequently, these fields were treated as a shared reported delay signal rather than independently verified measurements.

The arrival model excludes the target station's actual arrival and departure delay values from its input features.

## 5. Arrival Delay Prediction

### Problem Definition

Predict the reported arrival delay, in minutes, at the next station using the preceding station observation and route characteristics.

### Input Features

The arrival model uses 13 features:

- Train number.
- Target station code.
- Previous station code.
- Railway zone.
- Station sequence.
- Cumulative route distance.
- Segment distance.
- Scheduled segment travel time.
- Previous station reported delay.
- Scheduled previous departure hour.
- Scheduled target arrival hour.
- Weekday.
- Weekend indicator.

### Model Architecture

Algorithm: LightGBM Regressor.

Training objective: L1 regression.

Evaluation metric: Mean absolute error.

The model uses gradient-boosted decision trees to capture nonlinear relationships between historical delays, train identifiers, station characteristics and route information.

### Training Configuration

| Hyperparameter | Value |
|---|---:|
| Maximum estimators | 1,000 |
| Learning rate | 0.05 |
| Number of leaves | 63 |
| Minimum child samples | 100 |
| Subsample | 0.8 |
| Subsample frequency | 1 |
| Column sampling | 0.8 |
| L1 regularization | 0.1 |
| L2 regularization | 1.0 |
| Random state | 42 |
| Early stopping patience | 50 |

### Chronological Dataset Split

| Dataset | Service dates | Samples |
|---|---|---:|
| Training | September 1–21, 2024 | 777,544 |
| Validation | September 22–25, 2024 | 147,168 |
| Test | September 26–30, 2024 | 184,871 |
| Total | September 2024 | 1,109,583 |

The split is based on journey dates. Multi-day journeys may extend beyond their associated service dates.

### Held-Out Test Results

| Metric | Persistence baseline | LightGBM regression |
|---|---:|---:|
| MAE (minutes) | 9.9130 | 7.4776 |
| RMSE (minutes) | 30.4839 | 27.8077 |
| R² | 0.8323 | 0.8604 |
| Mean prediction bias (minutes) | -0.6423 | -1.6032 |
| Within 5 minutes | 61.07% | 69.76% |
| Within 10 minutes | 75.75% | 83.83% |
| Within 15 minutes | 83.60% | 89.57% |

The LightGBM model reduced MAE by approximately 24.57% compared with the persistence baseline.

Negative prediction bias indicates that the model underestimates reported arrival delays on average.

## 6. Arrival Uncertainty Prediction

Three independent LightGBM quantile regression models were trained:

| Model | Quantile |
|---|---:|
| P10 | 0.10 |
| P50 | 0.50 |
| P90 | 0.90 |

The models use the same arrival input features and optimize quantile loss.

P50 represents the estimated median arrival delay. P10 and P90 define a nominal 80% prediction interval.

Negative predictions are clipped to zero. Predicted quantiles are sorted when necessary to enforce P10 ≤ P50 ≤ P90.

### Held-Out Quantile Results

| Quantile | Residual baseline pinball loss | LightGBM pinball loss |
|---|---:|---:|
| P10 | 3.2350 | 1.8881 |
| P50 | 4.9565 | 3.7446 |
| P90 | 3.6530 | 2.8305 |

Lower pinball loss indicates better quantile prediction performance.

### Prediction Interval Evaluation

| Metric | Residual baseline | LightGBM quantiles |
|---|---:|---:|
| Nominal coverage | 80% | 80% |
| Observed coverage | 80.29% | 78.54% |
| Mean interval width | 20.14 min | 23.72 min |
| Median interval width | 24.00 min | 13.96 min |

The LightGBM quantile models improved individual quantile loss but did not outperform the residual baseline on both interval coverage and mean interval width.

Before quantile ordering, 6,749 test samples exhibited quantile crossing. No crossing remained after sorting.

Quantile sorting enforces ordering but does not guarantee probability calibration.

## 7. Historical Connection Risk Dataset

### Problem Definition

Estimate whether the reported timing of two trains would make a scheduled railway transfer infeasible under an assumed minimum transfer requirement.

### Connection Construction

Historical train arrivals and departures were matched at common stations.

The dataset construction used:

- Different incoming and connecting train identifiers.
- A scheduled connection gap between 15 and 180 minutes.
- An assumed minimum transfer requirement of 10 minutes.
- Reconstructed scheduled and reported event timestamps.
- Strict exclusion of identified event-order violation journeys.

### Target Definition

Actual connection gap = Reported departure of connecting train − Reported arrival of incoming train.

The connection is labeled as missed when the actual connection gap is less than 10 minutes.

This is a constructed transfer infeasibility proxy. It is not a record of whether a real passenger successfully boarded a connecting train.

### Constructed Dataset Distribution

| Class | Samples |
|---|---:|
| Feasible connections | 1,797,868 |
| Missed connection proxies | 156,410 |
| Total | 1,954,278 |
| Positive class prevalence | 8.00% |

### Scheduled Gap Risk Distribution

| Scheduled connection gap | Observed proxy risk |
|---|---:|
| 15–30 minutes | 22.42% |
| 31–60 minutes | 11.38% |
| 61–120 minutes | 6.27% |
| 121–180 minutes | 3.71% |

These percentages describe the constructed historical dataset and should not be interpreted as official railway connection failure rates.

## 8. Connection Feature Engineering

The connection classifier uses 18 features:

1. First train number.
2. Second train number.
3. Interchange station code.
4. Railway zone.
5. Scheduled connection gap.
6. First train historical mean arrival delay.
7. First train historical arrival delay standard deviation.
8. First train historical arrival observation count.
9. Second train historical mean departure delay.
10. Second train historical departure delay standard deviation.
11. Second train historical departure observation count.
12. First train history availability.
13. Second train history availability.
14. Scheduled arrival hour.
15. Scheduled departure hour.
16. Weekday.
17. Weekend indicator.
18. Overnight connection indicator.

### Historical Feature Cutoff

The prediction cutoff is defined as 24 hours before the scheduled interchange arrival.

Only historical statistics with event timestamps strictly earlier than the cutoff are retrieved.

Missing historical statistics are represented using missing numerical values, zero observation counts and history availability indicators.

The timestamp cutoff prevents direct inclusion of later event timestamps. However, actual publication times are unavailable, and retrospective journey-quality filtering may introduce look-ahead effects.

Therefore, complete real-world leakage prevention has not been independently established.

## 9. Connection Classification Model

Algorithm: LightGBM Classifier.

Objective: Binary classification.

Early stopping metric: Average precision.

The model was trained using chronological prediction cutoff windows, with additional boundary purging based on constructed label availability timestamps.

### Dataset Split

| Dataset | Samples | Positive labels |
|---|---:|---:|
| Training | 1,128,777 | 91,752 |
| Validation | 193,210 | 15,496 |
| Test | 277,561 | 21,452 |
| Total retained | 1,599,548 | 128,700 |

A total of 354,730 constructed pairs were excluded through warm-up and boundary-purging rules.

The test prediction cutoffs occurred from September 26 through September 29, 2024.

### Baseline Comparison

| Model | ROC-AUC | Average precision | Brier score |
|---|---:|---:|---:|
| Historical prevalence | 0.5000 | 0.0773 | 0.0713 |
| Scheduled gap baseline | 0.6973 | 0.1521 | 0.0679 |
| LightGBM uncalibrated | 0.8452 | 0.3599 | 0.0615 |
| LightGBM calibrated | 0.8452 | 0.3599 | 0.0592 |

The LightGBM classifier improved discrimination compared with the evaluated historical prevalence and scheduled gap baselines.

## 10. Probability Calibration

The following calibration approaches were evaluated:

- Uncalibrated classifier probabilities.
- Sigmoid calibration.
- Isotonic calibration.

Sigmoid calibration was selected based on the validation selection period Brier score.

Calibration and threshold selection used separate chronological subsets of the validation data, with boundary purging. The broader validation dataset had already been used during model selection, so this was not a fully independent calibration evaluation.

### Selected Classification Threshold

0.19281450286351903

The threshold was selected by maximizing F1 score on the validation selection period.

The threshold was frozen before final test evaluation.

### Held-Out Classification Results

| Metric | Uncalibrated, threshold 0.5 | Calibrated, selected threshold |
|---|---:|---:|
| Accuracy | 92.05% | 88.80% |
| Precision | 47.14% | 34.03% |
| Recall | 23.41% | 47.84% |
| F1 score | 0.3128 | 0.3977 |
| ROC-AUC | 0.8452 | 0.8452 |
| Average precision | 0.3599 | 0.3599 |
| Brier score | 0.061462 | 0.059245 |
| Log loss | 0.216231 | 0.209313 |

The calibrated probabilities reduced Brier score by approximately 3.61%.

The combined calibration and threshold change increased recall while reducing precision and overall accuracy.

The threshold is experimental and must not be treated as an operational railway safety threshold.

### Final Confusion Matrix

| Actual class | Predicted feasible | Predicted risk |
|---|---:|---:|
| Feasible | 236,216 | 19,893 |
| Missed connection proxy | 11,189 | 10,263 |

The classifier identified 10,263 positive test cases but missed 11,189 positive cases.

Therefore, a negative risk flag must not be interpreted as a guarantee of a successful connection.

## 11. Unseen Category Evaluation

| Metric | Known categories | Unseen categories |
|---|---:|---:|
| Samples | 271,350 | 6,211 |
| ROC-AUC | 0.8508 | 0.7487 |
| Recall | 49.81% | 16.78% |
| Brier score | 0.0567 | 0.1718 |
| Mean predicted risk | 7.52% | 6.87% |
| Observed proxy risk | 7.43% | 20.62% |

The model substantially underestimates risk for unseen categorical inputs.

The inference engine therefore exposes unseen category indicators and caution reasons.

These indicators communicate limitations but do not correct the underlying prediction errors.

## 12. Final Model Artifacts

| Artifact | Purpose |
|---|---|
| arrival_lightgbm_regressor.joblib | Arrival point prediction |
| arrival_lightgbm_quantiles.joblib | P10, P50 and P90 prediction |
| connection_lightgbm_classifier.joblib | Connection risk classification |
| connection_calibration.joblib | Probability calibration and threshold |

The four required runtime bundles occupy approximately 98 MiB.

Native LightGBM text exports are retained as supplementary artifacts.

The older fog_mode_models.joblib prototype is not part of the final inference pipeline.

## 13. Inference and Database Integration

### Inference Modules

- ml_inference.py
- historical_feature_lookup.py
- aws/dynamodb/dynamodb_predictions.py

The historical feature lookup was verified against 400 existing connection samples, including feature values and historical timestamps.

The historical lookup completed its verification run in 5.03 seconds on the development machine.

### DynamoDB Tables

| Table | Purpose |
|---|---|
| FogMode_TrainSchedules | Supplementary timetable storage |
| FogMode_TrainLiveStatus | Latest arrival predictions |
| FogMode_Connections | Latest connection risk predictions |

The supplementary timetable database contains 186,119 records.

Prediction storage supports numerical conversion, consistent reads, latest-state updates and JSON-compatible outputs.

## 14. End-to-End Integration Results

The final local integration test connected the actual trained models, historical feature retrieval and DynamoDB storage.

| Verification | Result |
|---|---|
| Model loading | Passed |
| Arrival prediction pipeline | Passed |
| Historical feature reconstruction | Passed |
| Connection prediction pipeline | Passed |
| Probability calibration | Passed |
| Saved evaluation consistency | Passed |
| DynamoDB write/read integration | Passed |
| JSON serialization | Passed |
| Temporary record cleanup | Passed |

Execution time: 5.95 seconds.

The end-to-end test used one historical sample per prediction pipeline. It does not establish production throughput, live prediction accuracy or cloud deployment readiness.

Integration report:

results/end_to_end_integration_report.json

## 15. Evaluation Reports

The following final evaluation reports are retained:

- final_arrival_test_metrics.csv
- final_arrival_test_predictions.csv
- final_quantile_test_metrics.csv
- final_interval_test_metrics.csv
- final_connection_test_metrics.csv
- final_connection_test_predictions.csv
- final_connection_subgroup_metrics.csv
- final_connection_reliability.csv
- end_to_end_integration_report.json

## 16. Research Limitations

1. Historical observations are limited to September 2024 service dates.
2. Winter fog performance has not been independently evaluated.
3. Weather and visibility measurements are not included in the final models.
4. GPS-based train position and speed are not supported model inputs.
5. Connection labels represent constructed transfer infeasibility.
6. Actual passenger boarding outcomes and cancellations are not modeled.
7. The 10-minute transfer requirement is an experimental assumption.
8. Connection predictions use a fixed 24-hour interchange-relative horizon.
9. Retrospective filtering and unavailable publication timestamps limit leakage assessment.
10. Historical connection pairs may be correlated because multiple pairs share train events.
11. The arrival model underestimates delays on average.
12. The LightGBM quantile interval has lower empirical coverage and greater mean width than the evaluated residual baseline.
13. The connection classifier misses more than half of positive test cases at the selected threshold.
14. Unseen categorical inputs exhibit substantial risk underestimation.
15. Historical statistics require updating before operational use.
16. The supplementary timetable originates from 2017.
17. AWS cloud deployment and live railway API integration remain unverified.
18. Dataset redistribution permissions require confirmation.

## 17. Conclusion

The FOG MODE ML component successfully demonstrates historical railway arrival delay prediction, quantile-based uncertainty estimation, calibrated connection risk classification and local DynamoDB integration.

The arrival model improves mean absolute error over the persistence baseline, while the connection classifier improves discrimination over the evaluated historical prevalence and scheduled gap baselines.

The complete local prediction pipeline has been successfully tested.

The implementation is ready for backend handover within the agreed development scope. Additional operational validation, updated datasets, live data integration and cloud deployment are necessary before production use.

No additional model training is planned for the current handover.