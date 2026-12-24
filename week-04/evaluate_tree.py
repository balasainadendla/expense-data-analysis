"""Week 4: evaluate a shallow decision tree on the Wine dataset."""
from pathlib import Path
import csv
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
    precision_recall_fscore_support, mean_absolute_error, mean_squared_error, r2_score)

ROOT = Path(__file__).resolve().parent
SEED = 42
LABELS = [0, 1, 2]


def evaluate():
    wine = load_wine()
    x, y = wine.data, wine.target
    dev, test = train_test_split(np.arange(len(y)), test_size=0.2,
                                stratify=y, random_state=SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x[dev], y[dev]))
    candidates = []
    for leaf in (1, 3):
        for depth in (1, 3, 5, None):
            model = make_pipeline(DecisionTreeClassifier(max_depth=depth,
                min_samples_leaf=leaf, random_state=SEED))
            scores = cross_validate(model, x[dev], y[dev], cv=folds,
                                    scoring='f1_macro', return_train_score=True)
            train = scores['train_score'].mean()
            val = scores['test_score'].mean()
            candidates.append((depth, leaf, train, val, train-val, model))
            if depth == 1 and leaf == 1:
                (ROOT / 'baseline_output.txt').write_text(
                    f'Depth 1, leaf 1: train macro F1={train:.6f}, validation macro F1={val:.6f}\n')
    depth, leaf, train, val, gap, model = max(candidates,
        key=lambda c: (c[3], -(c[0] if c[0] is not None else float('inf')), c[1]))
    model.fit(x[dev], y[dev])
    pred = model.predict(x[test])
    matrix = confusion_matrix(y[test], pred, labels=LABELS)
    p, r, f, support = precision_recall_fscore_support(y[test], pred, labels=LABELS, zero_division=0)
    acc = accuracy_score(y[test], pred)
    macro = f1_score(y[test], pred, average='macro')
    with (ROOT / 'candidate_scores.csv').open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(['max_depth','min_samples_leaf','train_macro_f1','validation_macro_f1','gap'])
        for d, l, tr, va, g, _ in candidates:
            writer.writerow([str(d), l, f'{tr:.6f}', f'{va:.6f}', f'{g:.6f}'])
    actual = np.array([10, 20, 30])
    estimate = np.array([12, 18, 33])
    mae = mean_absolute_error(actual, estimate)
    mse = mean_squared_error(actual, estimate)
    lines = [f'Development rows: {len(dev)}; held-out rows: {len(test)}',
        f'Selected depth={depth}, leaf={leaf}, validation macro F1={val:.6f}',
        f'Held-out accuracy={acc:.6f}; macro F1={macro:.6f}',
        'Confusion matrix (rows actual, columns predicted; labels 0,1,2):',
        *[','.join(map(str, row)) for row in matrix],
        'Class,precision,recall,F1,support']
    lines += [f'{i},{p[i]:.6f},{r[i]:.6f},{f[i]:.6f},{support[i]}' for i in LABELS]
    errors = np.flatnonzero(y[test] != pred)
    if len(errors):
        j = errors[0]
        lines.append(f'Mistake: Wine row {test[j]}, actual class {y[test[j]]}, predicted class {pred[j]}')
    else:
        lines.append('No held-out errors on this split.')
    lines += [f'Class 0 hand precision: {matrix[0,0]}/{matrix[:,0].sum()}; recall: {matrix[0,0]}/{matrix[0].sum()}',
        f'Regression example: actual={actual.tolist()}, predicted={estimate.tolist()}',
        f'MAE={mae:.6f}; MSE={mse:.6f}; RMSE={np.sqrt(mse):.6f}; R2={r2_score(actual,estimate):.6f}',
        'Hand MAE=(2+2+3)/3=7/3']
    (ROOT / 'results.txt').write_text('\n'.join(lines)+'\n')
    (ROOT / 'selected_tree.txt').write_text(export_text(model[-1], feature_names=wine.feature_names))
    print('\n'.join(lines))
    return locals()


if __name__ == '__main__':
    evaluate()
