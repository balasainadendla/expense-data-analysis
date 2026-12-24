# Week 4 - Evaluation and Decision Tree

Compare shallow and unrestricted decision trees on the built-in scikit-learn Wine dataset. The inputs are 13 chemical measurements per sample; the output is one of three cultivar classes (0, 1, 2). The 178 rows come from `load_wine()`; no external download is required. The separate three-pair regression example is fictional. This small teaching dataset and one fixed test split do not establish real-world performance. Sheet 3 was not provided, so the baseline is based on the supplied Sheet 6 practical rather than an exact reproduction of the walkthrough.

## Run
Use Python 3.11 or newer. From this folder:

```sh
python -m pip install -r requirements.txt
python evaluate_tree.py
python test_tree.py
```

The first script saves the baseline, candidate scores, selected tree rules and metrics. The second reruns the experiment and generates `test_report.csv` (10 checks; tolerance 1e-9). Empty prediction input is rejected with ValueError; one valid row gives one prediction.

## Method
Stratified 80/20 split, seed 42: 142 development and 36 test rows. The same five stratified development folds are used for every candidate. Pipeline contains a DecisionTreeClassifier (Gini criterion, best splitter, seed 42); scaling is unnecessary for tree splits. Compare max_depth 1, 3, 5 and unrestricted first at leaf size 1, then at leaf size 3. Only depth changes within each leaf-size group. Select by mean validation macro F1, preferring shallower depth and then larger leaves for exact ties. Fit the selected model on all development rows and evaluate on the held-out test once. The test set is not a tuning dataset because using it to choose settings would bias the final performance estimate.

## Results and observations
See `candidate_scores.csv` for the full grid. At leaf size 1, depth 1 has train/validation macro F1 of 0.5300/0.4928; depth 3 has 0.9968/0.8987; depth 5 has 1.0000/0.9055; unrestricted has 1.0000/0.9055. The gap grows from 0.0372 to 0.0945 between depths 1 and 5. The unrestricted tree offers no validation improvement over depth 5. Increasing leaf size to 3 reduces the gap for deeper candidates but also lowers their validation score.

Selected depth 5, leaf size 1; held-out accuracy 94.44% (34/36), macro F1 0.945741. Wine row 134 (true class 2) is predicted as class 1; the tree's learned splits do not perfectly separate these classes. See `results.txt` for the labeled matrix and all per-class metrics, and `selected_tree.txt` for the rules.

Hand calculation for class 0: precision = 11/11 = 1; recall = 11/12 = 0.916667. Matrix total = 36. Macro F1 is the unweighted mean of per-class F1. Regression example: actual [10,20,30], predicted [12,18,33]; MAE = (2+2+3)/3 = 2.333333. MSE, RMSE and R2 are also in `results.txt`.

## Files
`PLAN.md` records inputs, expected outputs and order. `evaluate_tree.py` and `test_tree.py` are runnable source; `requirements.txt` pins tested dependencies. `baseline_output.txt`, `candidate_scores.csv`, `results.txt`, `selected_tree.txt` and `test_report.csv` provide generated evidence. The baseline is saved before other depth and leaf variations. A successful run reproduces the displayed metrics and 10/10 passing checks.
