# Week 3 - Simple Predictor Comparison

This project compares supervised learning models for numeric prediction and categorical prediction. It uses a fictional delivery-time example for regression and the required Wine teaching dataset for classification.

## Purpose, data provenance and limitations

The 20 synthetic delivery rows are generated in `datasets()` with distances 1–20 km, a quadratic time relationship and fixed noise. No real delivery records are used. The target is delivery time in minutes. Classification uses scikit-learn's built-in `load_wine()` dataset (178 rows, 13 numeric chemical features, three cultivar labels 0–2). This is a teaching substitute for the fictional late/on-time scenario, not a delivery classifier. Regression predicts a numeric value; classification predicts a category. Neither result demonstrates real deployment performance. The regression dataset is tiny and intentionally quadratic, and only four held-out rows are available. Sheet 3 was not provided: the initial baseline follows Sheet 6, not an exact walkthrough reproduction.

## Run

Use Python 3.11 or newer. From this folder:

```sh
python -m pip install -r requirements.txt
python compare_predictors.py
python test_predictors.py
```

Dependencies are pinned to the tested NumPy and scikit-learn versions. The scripts write output files in this folder; tests repeat the same deterministic experiment for regression testing. No external data download is required.

## Method

Seed 42; 80/20 development/held-out split (16/4 regression, 142/36 classification, stratified for classification). All candidates share the same precomputed development folds: four-fold regression and five-fold stratified classification. First compare mean dummy versus linear regression and scaled logistic versus KNN k=3; save the baseline. Then compare polynomial degrees 2/3 and KNN k=5/7 plus SVM. Scaling is inside classification pipelines and is fitted only on each training fold. Select by lowest mean CV MAE or highest mean CV accuracy, refit on the development set and evaluate the winners on the held-out rows without tuning on them.

## Comparison report

| Regression model | Development CV MAE (minutes) |
|---|---:|
| Dummy | 24.3109 |
| Linear | 3.6955 |
| Polynomial degree 2 | 1.5660 |
| Polynomial degree 3 | 1.8048 |

| Classifier | Development CV accuracy |
|---|---:|
| Logistic regression | 97.91% |
| KNN k=3 | 93.69% |
| KNN k=5 | 95.07% |
| KNN k=7 | 95.79% |
| SVM | 98.62% |

Selected regression: degree 2, held-out MAE 1.1399 minutes. Selected classifier: SVM, held-out accuracy 97.22% (35/36). Degree 3 is worse on development folds than degree 2; increasing K improved development accuracy for these KNN candidates but does not prove a universal rule. At 2 km the regression model predicted 15.87 minutes versus actual 18.60, an error of 2.73 minutes. Wine row 130 was classified as class 1 instead of 2. Empty classification input correctly raises ValueError; a single regression input returns one finite prediction.

## Deliverables

- `PLAN.md`: inputs, operations and expected outputs.
- `compare_predictors.py`: runnable data generation and model comparison.
- `baseline_output.txt`: initial development scores before variations.
- `results.txt`: actual scores, split sizes and error examples.
- `heldout_predictions.csv`: same held-out IDs and actual/predicted values for the selected models.
- `test_predictors.py` and `test_report.csv`: 11 executed checks, including normal, single-row and empty-input cases. Numeric metric tolerance is 1e-9.
- `requirements.txt`: reproducible dependencies.

A successful run reproduces the saved results to the displayed precision and reports 11/11 passing tests. Source: built-in scikit-learn Wine dataset and self-created synthetic numeric data.
