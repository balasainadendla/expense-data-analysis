"""Run checks and save actual test evidence."""
import csv
import numpy as np
from evaluate_tree import ROOT, evaluate


def main():
    d = evaluate()
    rows = []
    def check(case, inputs, expected, actual, passed):
        rows.append([case, inputs, expected, str(actual), 'PASS' if passed else 'FAIL'])
    def close(case, inputs, expected, actual):
        check(case, inputs, expected, f'{actual:.8f}', np.isclose(expected, actual, atol=1e-9, rtol=0))
    m = d['matrix']
    check('T01 split', 'development/test IDs', '0 overlap', len(set(d['dev']) & set(d['test'])), not(set(d['dev']) & set(d['test'])))
    check('T02 shape', '36 test rows', '(36,)', d['pred'].shape, d['pred'].shape == (36,))
    check('T03 classes', 'test predictions', 'subset of 0,1,2', sorted(set(d['pred'])), set(d['pred']) <= {0,1,2})
    check('T04 matrix total', 'confusion matrix', 36, m.sum(), m.sum() == len(d['test']))
    close('T05 precision', 'class 0', m[0,0]/m[:,0].sum(), d['p'][0])
    close('T06 recall', 'class 0', m[0,0]/m[0].sum(), d['r'][0])
    close('T07 macro F1', 'three class F1 values', np.mean(d['f']), d['macro'])
    close('T08 MAE', '10,20,30 vs 12,18,33', 7/3, d['mae'])
    one = d['model'].predict(d['x'][d['test'][:1]])
    check('T09 single row', '1 x 13 features', '(1,)', one.shape, one.shape == (1,))
    try:
        d['model'].predict(np.empty((0,13)))
        actual = 'accepted'
    except ValueError:
        actual = 'ValueError'
    check('T10 empty input', '0 x 13 features', 'ValueError', actual, actual == 'ValueError')
    with (ROOT / 'test_report.csv').open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['case_id','input','expected','actual','result'])
        writer.writerows(rows)
    passed = sum(row[-1] == 'PASS' for row in rows)
    print(f'{passed}/{len(rows)} tests passed')
    if passed != len(rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
