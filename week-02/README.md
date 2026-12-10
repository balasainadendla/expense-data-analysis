# Week 2 - Study-time Statistics

A small numerical experiment on eight fictional study-hour and quiz-mark pairs. It demonstrates descriptive statistics, vector operations, correlation, outliers and gradient descent without training a predictive model.

## Limitations and data provenance
The baseline uses the eight paired values shown in the Sheet 6 beginner guide. The independent values are newly invented teaching data, not real student records. The sample is small and deliberately patterned; correlation is not evidence that studying causes higher marks. A constant vector has undefined correlation because its standard deviation is zero. Sheet 3 was not provided, so its exact walkthrough is not reproduced. The gradient objective is a chosen illustrative quadratic, not a verified copy of the lesson's objective.

## Setup and execution
Use Python 3.10+ and run from this folder:

```sh
python -m pip install -r requirements.txt
python study_statistics.py
python test_statistics.py
```

For the calculation notebook, optionally install Jupyter (`python -m pip install notebook`) and open `calculations.ipynb`, then run all cells from this folder.

## Files and expected output
- `PLAN.md`: inputs and implementation plan.
- `study_statistics.py`: all inputs, calculations and SVG plotting code.
- `baseline_output.txt`: supplied Sheet 6 sample results, saved before the independent run.
- `results.txt`: independent data, outlier and gradient results.
- `loss_history.csv`: losses at iterations 0 through 20 for every rate.
- `loss_plot.svg`: generated plot (open in browser).
- `test_statistics.py` and `test_report.csv`: actual checks with input, expected, actual and PASS/FAIL. Numerical tolerance: 1e-9.
- `calculations.ipynb`: calculation steps and interactive notebook.

A successful run writes these output files; the test script reports 11/11 checks passed.

## Results and observations
Population variance divides by n (ddof=0); sample variance and sample covariance divide by n-1 (ddof=1). Both population and sample standard deviations are shown.

| Statistic | Original independent data | Outlier: 5 to 25 |
| --- | ---: | ---: |
| Mean | 3 | 5.5 |
| Median | 3 | 3 |
| Population variance | 1.5 | 55.25 |
| Sample variance | 1.714286 | 63.142857 |
| Correlation | 0.974201 | 0.733804 |

The mean and variance are sensitive to an extreme observation; the median stays unchanged. The 25-hour value is deliberately impossible for one day and is used only as a stress test.

## Gradient descent
Minimize L(w)=(w-3)^2 using derivative 2(w-3), starting at w=0 for 20 steps. Only the learning rate changes: 0.01, 0.05 and 0.1. The extra 0.05 rate satisfies the three-rate comparison.

| Learning rate | Initial loss | Final loss |
| --- | ---: | ---: |
| 0.01 | 9 | 4.011304 |
| 0.05 | 9 | 0.133028 |
| 0.1 | 9 | 0.001196 |

All three decrease at every step. Rate 0.1 converges fastest in this particular experiment; it is not universally best.

![Loss against iteration](loss_plot.svg)
