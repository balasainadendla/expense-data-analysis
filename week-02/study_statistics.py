"""Week 2: descriptive statistics and gradient descent."""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE_HOURS = [1, 1.5, 2, 2.5, 3, 3.5, 4, 5]
BASE_MARKS = [42, 48, 55, 62, 68, 74, 81, 88]
HOURS = [1, 2, 2, 3, 3, 4, 4, 5]
MARKS = [45, 53, 58, 60, 69, 73, 78, 88]
RATES = [0.01, 0.05, 0.1]
STEPS = 20


def summarize(values):
    x = np.asarray(values, dtype=float)
    return [np.mean(x), np.median(x), np.var(x), np.var(x, ddof=1),
            np.std(x), np.std(x, ddof=1)]


def correlation(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def describe(x, y):
    names = ['Mean', 'Median', 'Population variance', 'Sample variance',
             'Population SD', 'Sample SD']
    lines = [f'{name}: {value:.6f}' for name, value in zip(names, summarize(x))]
    lines += [f'Dot product: {np.dot(x, y):.6f}',
              f'Sample covariance: {np.cov(x, y, ddof=1)[0, 1]:.6f}']
    r = correlation(x, y)
    lines.append('Correlation: undefined' if r is None else f'Correlation: {r:.6f}')
    return '\n'.join(lines) + '\n'


def gradient_descent(rate, steps=STEPS):
    # Minimize L(w) = (w - 3)^2; derivative = 2(w - 3).
    w = 0.0
    losses = [(w - 3) ** 2]
    for _ in range(steps):
        w -= rate * 2 * (w - 3)
        losses.append((w - 3) ** 2)
    return w, losses


def save_plot(histories):
    # Draw the actual loss histories on linear axes in a portable SVG.
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 650 400">',
             '<rect width="650" height="400" fill="white"/>',
             '<g font-family="sans-serif" font-size="13" fill="#222">',
             '<text x="325" y="24" text-anchor="middle" font-size="20">Gradient descent: loss vs iteration</text>']
    for loss in range(0, 10, 3):
        y = 330 - loss * 30
        parts.append(f'<path d="M60 {y} H560" stroke="#ddd"/><text x="50" y="{y+4}" text-anchor="end">{loss}</text>')
    for step in range(0, 21, 5):
        x = 60 + step * 25
        parts.append(f'<text x="{x}" y="350" text-anchor="middle">{step}</text>')
    parts.append('<path d="M60 45 V330 H560" fill="none" stroke="#222"/><text x="310" y="380" text-anchor="middle">Iteration</text><text transform="translate(18 190) rotate(-90)" text-anchor="middle">Loss</text>')
    for i, (rate, losses) in enumerate(histories.items()):
        color = ['#2563eb', '#16803c', '#c2410c'][i]
        points = ' '.join(f'{60+j*25},{330-loss*30:.2f}' for j, loss in enumerate(losses))
        parts.append(f'<polyline points="{points}" stroke="{color}" stroke-width="2.5" fill="none"/><text x="570" y="{65+i*22}" fill="{color}">LR {rate}</text>')
    parts.append('</g></svg>')
    (ROOT / 'loss_plot.svg').write_text('\n'.join(parts), encoding='utf-8')


def main():
    baseline = describe(BASE_HOURS, BASE_MARKS)
    (ROOT / 'baseline_output.txt').write_text(baseline, encoding='utf-8')
    outlier = HOURS.copy()
    outlier[-1] = 25
    result = 'Independent data\n' + describe(HOURS, MARKS)
    result += '\nOutlier (5 -> 25 hours)\n' + describe(outlier, MARKS)
    result += '\nConstant-vector correlation: ' + str(correlation([5]*8, MARKS)) + ' (undefined)\n'
    histories = {}
    for rate in RATES:
        w, losses = gradient_descent(rate)
        histories[rate] = losses
        decreasing = all(b < a for a, b in zip(losses, losses[1:]))
        result += f'LR {rate}: initial={losses[0]:.6f}, final={losses[-1]:.6f}, w={w:.6f}, decreasing={decreasing}\n'
    with (ROOT / 'loss_history.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['iteration'] + [f'lr_{r}' for r in RATES])
        for i in range(STEPS + 1):
            writer.writerow([i] + [f'{histories[r][i]:.8f}' for r in RATES])
    save_plot(histories)
    (ROOT / 'results.txt').write_text(result, encoding='utf-8')
    print(result, end='')


if __name__ == '__main__':
    main()
