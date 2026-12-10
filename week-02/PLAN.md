# Implementation plan
Inputs: eight fictional daily study-hour values paired with quiz marks (out of 100), a second version with one outlier, and a constant vector. Use the supplied Sheet 6 sample first; then change both lists for the independent task. Sheet 3 is not available, so the baseline is a substitute, not an exact reproduction of its walkthrough.

Expected outputs: descriptive statistics, dot product, covariance and correlation, an outlier comparison, loss history for three learning rates, a labelled plot, and a test report.

Order: compute and save baseline statistics; compute independent statistics; change one study-hour value; check constant vector; run gradient descent with identical initial values; compare losses and verify calculations by hand. Dependencies: Python 3 and NumPy. Plot is a standalone SVG written by Python; no plotting package needed.
