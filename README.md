# Expense Data Cleaning & Exploratory Analysis

Week 1 – Task 01: Data Preprocessing

A beginner-friendly Python project using NumPy, Pandas and Matplotlib to clean fictional expense records and analyze category-wise spending in INR.

## Run the project

```bash
python -m pip install -r requirements.txt
python expense_analysis.py
python -m unittest -v
```

The program reads expenses.csv and generates clean.csv, category_totals.csv and expense_chart.png (a labelled bar chart).

## Cleaning method

- Standardize category capitalization and whitespace.
- Replace missing categories with Other.
- Remove missing, nonnumeric, infinite or negative amounts.
- Remove invalid dates and duplicates.
- Calculate category totals and average expense.

## Observations

15 original records; 12 cleaned records; 2 duplicates and 1 missing amount removed; 1 missing category replaced. No remaining missing values or duplicates. Total expense: INR 2750. Average: INR 229.17.

| Category | Total (INR) |
| --- | ---: |
| Shopping | 850 |
| Utilities | 800 |
| Food | 550 |
| Entertainment | 250 |
| Transport | 210 |
| Other | 90 |

Shopping has the highest expense and Other has the lowest.

![Category-wise expense totals](expense_chart.svg)

## Testing evidence

See test_expense_analysis.py, test_results.txt and execution_output.txt. Eight tests passed, covering the normal dataset, duplicates, missing category, missing amount, invalid amounts, zero amount, invalid date and empty dataset.

## Limitations

The dataset is small and fictional. Removing unknown amounts can underestimate spending. Identical same-day transactions may be legitimate but are treated as duplicates without a transaction ID. Negative amounts (refunds) are unsupported. The input CSV must contain Date, Category and Amount.
