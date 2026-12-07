import unittest

import pandas as pd
from expense_analysis import clean_expenses, category_totals, PROJECT_DIR


class ExpenseTests(unittest.TestCase):
    def make_data(self, rows):
        return pd.DataFrame(rows, columns=['Date', 'Category', 'Amount'])

    def test_normal_dataset(self):
        data = pd.read_csv(PROJECT_DIR / 'expenses.csv')
        cleaned = clean_expenses(data)
        self.assertEqual(len(data), 15)
        self.assertEqual(len(cleaned), 12)
        self.assertFalse(cleaned.isna().any().any())
        self.assertFalse(cleaned.duplicated().any())
        self.assertEqual(category_totals(cleaned).sum(), 2750)

    def test_duplicate(self):
        row = ['2026-12-01', 'Food', 100]
        self.assertEqual(len(clean_expenses(self.make_data([row, row]))), 1)

    def test_missing_category(self):
        result = clean_expenses(self.make_data([['2026-12-01', None, 100]]))
        self.assertEqual(result.iloc[0]['Category'], 'Other')

    def test_missing_amount(self):
        self.assertTrue(clean_expenses(self.make_data([['2026-12-01', 'Food', None]])).empty)

    def test_invalid_amounts(self):
        rows = [['2026-12-01', 'Food', value] for value in [-10, 'abc', 'inf']]
        self.assertTrue(clean_expenses(self.make_data(rows)).empty)

    def test_zero_amount(self):
        result = clean_expenses(self.make_data([['2026-12-01', 'Food', 0]]))
        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]['Amount'], 0)

    def test_invalid_date(self):
        self.assertTrue(clean_expenses(self.make_data([['bad date', 'Food', 100]])).empty)

    def test_empty_dataset(self):
        result = clean_expenses(self.make_data([]))
        self.assertTrue(result.empty)
        self.assertTrue(category_totals(result).empty)


if __name__ == '__main__':
    unittest.main(verbosity=2)
