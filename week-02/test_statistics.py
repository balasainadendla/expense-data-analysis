"""Generate a test report from actual calculations (not pre-marked)."""
import csv
import math
from study_statistics import ROOT, HOURS, MARKS, RATES, summarize, correlation, gradient_descent


def main():
    cases = []

    def check(case, inputs, expected, actual):
        passed = (math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
                  if isinstance(expected, (int, float)) and not isinstance(expected, bool)
                  else actual == expected)
        cases.append([case, inputs, str(expected), str(actual), 'PASS' if passed else 'FAIL'])

    stats = summarize(HOURS)
    check('T01 mean', str(HOURS), 3.0, float(stats[0]))
    check('T02 population variance', str(HOURS), 12/8, float(stats[2]))
    check('T03 sample variance', str(HOURS), 12/7, float(stats[3]))
    w, losses = gradient_descent(0.1, 1)
    check('T04 first gradient step', 'w=0; rate=0.1', 0.6, w)
    check('T05 first loss', 'w=0.6', 5.76, losses[-1])
    check('T06 constant vector', '[5]*8; paired marks', None, correlation([5]*8, MARKS))
    changed = summarize(HOURS[:-1] + [25])
    check('T07 outlier mean', '5 -> 25', 5.5, float(changed[0]))
    check('T08 outlier median', '5 -> 25', 3.0, float(changed[1]))
    for i, rate in enumerate(RATES, 9):
        _, losses = gradient_descent(rate)
        check(f'T{i:02d} decreasing loss', f'rate={rate}; 20 steps', True,
              len(losses) == 21 and all(b < a for a, b in zip(losses, losses[1:])))
    with (ROOT / 'test_report.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'input', 'expected', 'actual', 'result'])
        writer.writerows(cases)
    count = sum(row[-1] == 'PASS' for row in cases)
    print(f'{count}/{len(cases)} tests passed')
    if count != len(cases):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
