"""Week 3: compare simple supervised predictors."""
from pathlib import Path
import csv
import numpy as np
from sklearn.datasets import load_wine
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.metrics import mean_absolute_error, accuracy_score

ROOT = Path(__file__).resolve().parent
SEED = 42


def datasets():
    # Fictional delivery minutes: curved relationship plus small fixed noise.
    distance = np.arange(1, 21, dtype=float).reshape(-1, 1)
    noise = np.array([0, 2, -1, 1, -2] * 4)
    minutes = 12 + 2 * distance[:, 0] + 0.15 * distance[:, 0] ** 2 + noise
    wine = load_wine()
    return (distance, minutes), (wine.data, wine.target)


def compare():
    (x, y), (a, b) = datasets()
    rd, rt = train_test_split(np.arange(len(y)), test_size=0.2, random_state=SEED)
    cd, ct = train_test_split(np.arange(len(b)), test_size=0.2, random_state=SEED, stratify=b)
    rf = list(KFold(4, shuffle=True, random_state=SEED).split(x[rd]))
    cf = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(a[cd], b[cd]))
    reg = {'Dummy': DummyRegressor(), 'Linear': LinearRegression()}
    cls = {'Logistic': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
           'KNN k=3': make_pipeline(StandardScaler(), KNeighborsClassifier(3))}

    def reg_score(model):
        return -cross_val_score(model, x[rd], y[rd], cv=rf, scoring='neg_mean_absolute_error').mean()

    def cls_score(model):
        return cross_val_score(model, a[cd], b[cd], cv=cf, scoring='accuracy').mean()

    rs = {name: reg_score(model) for name, model in reg.items()}
    cs = {name: cls_score(model) for name, model in cls.items()}
    baseline = '\n'.join([f'{n}: CV MAE={v:.4f}' for n, v in rs.items()] +
                         [f'{n}: CV accuracy={v:.4f}' for n, v in cs.items()]) + '\n'
    (ROOT / 'baseline_output.txt').write_text(baseline)
    # Controlled variation: same development rows and folds; no test scores used.
    for degree in (2, 3):
        name = f'Polynomial degree={degree}'
        reg[name] = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())
        rs[name] = reg_score(reg[name])
    for k in (5, 7):
        name = f'KNN k={k}'
        cls[name] = make_pipeline(StandardScaler(), KNeighborsClassifier(k))
        cs[name] = cls_score(cls[name])
    cls['SVM'] = make_pipeline(StandardScaler(), SVC())
    cs['SVM'] = cls_score(cls['SVM'])
    rn, cn = min(rs, key=rs.get), max(cs, key=cs.get)
    rm = reg[rn].fit(x[rd], y[rd])
    cm = cls[cn].fit(a[cd], b[cd])
    rp, cp = rm.predict(x[rt]), cm.predict(a[ct])
    mae, acc = mean_absolute_error(y[rt], rp), accuracy_score(b[ct], cp)
    worst = int(np.argmax(abs(y[rt] - rp)))
    errors = np.flatnonzero(b[ct] != cp)
    lines = [f'Regression: development={len(rd)}, held-out={len(rt)}',
             f'Classification: development={len(cd)}, held-out={len(ct)}',
             'Development CV (lower MAE / higher accuracy is better):']
    lines += [f'{n}: MAE={v:.4f}' for n, v in rs.items()]
    lines += [f'{n}: accuracy={v:.4f}' for n, v in cs.items()]
    lines += [f'Selected regression: {rn}; held-out MAE={mae:.4f} minutes',
              f'Selected classification: {cn}; held-out accuracy={acc:.4f}',
              f'Largest regression error: distance={x[rt][worst,0]:.0f} km, actual={y[rt][worst]:.2f}, predicted={rp[worst]:.2f}, absolute error={abs(y[rt][worst]-rp[worst]):.2f}',
              f'Classification errors: {len(errors)}/{len(ct)}']
    if len(errors):
        j = errors[0]
        lines.append(f'Example misclassification: Wine row={ct[j]}, actual={b[ct][j]}, predicted={cp[j]}')
    else:
        lines.append('No classification error on this split; inspect regression error instead.')
    (ROOT / 'results.txt').write_text('\n'.join(lines) + '\n')
    with (ROOT / 'heldout_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['task', 'row_id', 'actual', 'predicted'])
        writer.writerows(('regression', i, f'{v:.6f}', f'{p:.6f}') for i, v, p in zip(rt, y[rt], rp))
        writer.writerows(('classification', i, int(v), int(p)) for i, v, p in zip(ct, b[ct], cp))
    print('\n'.join(lines))
    return locals()


if __name__ == '__main__':
    compare()
