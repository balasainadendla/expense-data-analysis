"""Normal and boundary tests; report actual behavior."""
import csv
import numpy as np
from compare_predictors import ROOT, compare


def main():
    d = compare()
    rows = []

    def check(case, inputs, expected, actual, passed):
        rows.append([case, inputs, expected, str(actual), 'PASS' if passed else 'FAIL'])

    for prefix, dev, test, total, folds in [('R', d['rd'], d['rt'], 20, d['rf']), ('C', d['cd'], d['ct'], 178, d['cf'])]:
        overlap = len(set(dev) & set(test))
        check(prefix+'01 split isolation', f'{len(dev)} dev/{len(test)} test', '0 overlapping rows', overlap, overlap == 0 and len(dev)+len(test)==total)
        coverage = sorted(np.concatenate([v for _, v in folds]).tolist()) == list(range(len(dev)))
        check(prefix+'02 shared CV', 'same saved folds reused by every candidate', 'all dev rows evaluated once', coverage, coverage)
    rp, cp = d['rp'], d['cp']
    check('R03 prediction shape', 'held-out distances', '(4,)', rp.shape, rp.shape == (4,))
    check('C03 prediction shape', 'held-out Wine features', '(36,)', cp.shape, cp.shape == (36,))
    valid = set(cp.tolist()) <= {0, 1, 2}
    check('C04 class membership', 'Wine predictions', 'labels in {0,1,2}', sorted(set(cp.tolist())), valid)
    manual_mae = float(np.abs(d['y'][d['rt']] - rp).mean())
    check('R04 metric', 'held-out actual and predicted minutes', f'{d["mae"]:.8f}', f'{manual_mae:.8f}', np.isclose(manual_mae, d['mae'], atol=1e-9, rtol=0))
    manual_acc = float(np.mean(d['b'][d['ct']] == cp))
    check('C05 metric', 'held-out true and predicted classes', f'{d["acc"]:.8f}', f'{manual_acc:.8f}', np.isclose(manual_acc, d['acc'], atol=1e-9, rtol=0))
    one = d['rm'].predict([[5.0]])
    check('R05 single row', 'one distance: 5 km', 'one finite value', one.shape, one.shape==(1,) and np.isfinite(one).all())
    try:
        d['cm'].predict(np.empty((0, 13)))
        actual = 'accepted'
    except ValueError:
        actual = 'ValueError'
    check('C06 empty input', '0 rows x 13 features', 'ValueError', actual, actual == 'ValueError')
    with (ROOT / 'test_report.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case_id', 'input', 'expected_behavior', 'actual_behavior', 'result'])
        writer.writerows(rows)
    passed = sum(row[-1]=='PASS' for row in rows)
    print(f'{passed}/{len(rows)} tests passed')
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
