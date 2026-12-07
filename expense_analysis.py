"""Clean a fictional expense dataset and generate a category-wise report."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent


def clean_expenses(data):
    data = data.copy()

    # Standardize categories and replace missing categories with 'Other'.
    data['Category'] = data['Category'].fillna('').str.strip().str.title()
    data['Category'] = data['Category'].replace('', 'Other')

    # Convert amounts to numbers and remove missing or invalid values.
    data['Amount'] = pd.to_numeric(data['Amount'], errors='coerce')
    data = data[np.isfinite(data['Amount']) & (data['Amount'] >= 0)]

    # Remove invalid dates and duplicate records.
    data['Date'] = pd.to_datetime(data['Date'], format='%Y-%m-%d', errors='coerce')
    data = data.dropna(subset=['Date']).drop_duplicates()
    data['Date'] = data['Date'].dt.strftime('%Y-%m-%d')
    return data.reset_index(drop=True)


def category_totals(data):
    return data.groupby('Category')['Amount'].sum().sort_values(ascending=False)


def main():
    raw = pd.read_csv(PROJECT_DIR / 'expenses.csv')
    clean = clean_expenses(raw)
    totals = category_totals(clean)

    clean.to_csv(PROJECT_DIR / 'clean.csv', index=False)
    totals.to_csv(PROJECT_DIR / 'category_totals.csv', header=['Total_Amount'])

    print('Original records:', len(raw))
    print('Cleaned records:', len(clean))
    print('Removed records:', len(raw) - len(clean))
    print('Remaining missing values:', clean.isna().sum().sum())
    print('Remaining duplicates:', clean.duplicated().sum())
    print('\nCategory-wise expense totals (INR):')
    print(totals.to_string())
    print(f'\nTotal expense: INR {totals.sum():.2f}')
    if not clean.empty:
        print(f'Average expense: INR {np.mean(clean["Amount"]):.2f}')

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(totals.index, totals.values)
    ax.set_title('Category-wise Expense Totals')
    ax.set_xlabel('Expense Category')
    ax.set_ylabel('Total Amount (INR)')
    ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set_ylim(0, max(1, totals.max() * 1.18) if not totals.empty else 1)
    ax.tick_params(axis='x', labelrotation=15)
    fig.tight_layout()
    fig.savefig(PROJECT_DIR / 'expense_chart.png', dpi=160)
    plt.close(fig)
    print('\nGenerated clean.csv, category_totals.csv and expense_chart.png.')


if __name__ == '__main__':
    main()
