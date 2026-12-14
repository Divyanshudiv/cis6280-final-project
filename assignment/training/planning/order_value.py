"""A linear comparison of four-box orders using RGB-estimated shape and color."""

import numpy as np


def features(visual, orders):
    """Return one 43-element feature vector per complete order."""
    if len(visual) != 4:
        raise ValueError("Expected four visual estimates")
    items = []
    for width, height, color in visual:
        w, h = (width - 55.) / 5., (height - 70.) / 15.
        wide = float(width >= 59)
        items.append([w, h, wide, color == "purple", color == "blue", w*h, wide*h])
    orders = np.asarray(orders, dtype=int)
    if orders.ndim != 2 or orders.shape[1] != 4 or not np.all(np.sort(orders) == np.arange(4)):
        raise ValueError("Expected complete permutations of the four boxes")
    boxes = np.asarray(items, dtype=float)[orders]
    w, h = boxes[:, :, 0], boxes[:, :, 1]
    lower, upper = w[:, :-1], w[:, 1:]
    low_h, high_h = h[:, :-1], h[:, 1:]
    edges = np.stack([np.maximum(upper - lower, 0), lower * upper, low_h * high_h,
                      lower * high_h, low_h * upper], axis=-1)
    return np.concatenate((boxes.reshape(len(orders), 28), edges.reshape(len(orders), 15)), axis=1)


def completions(visual, placed, available):
    """Follow each candidate with the contact guide's shortest-then-narrowest order."""
    order = sorted(available, key=lambda i: (visual[i][1], visual[i][0], i))
    return [tuple(placed) + (i,) + tuple(k for k in order if k != i) for i in available]


def rank(visual, placed, available, means, default, weights):
    """Only the forecast tree can override the default, subject to the learned check."""
    if len(visual) != 4 or sorted([*placed, *available]) != list(range(4)):
        values = np.zeros(len(available))
    else:
        plans = completions(visual, placed, available)
        values = features(visual, plans) @ weights
    original = available.index(default)
    keep = values >= values[original] - 1e-9
    best = int(np.argmax(np.where(keep, means, -np.inf)))
    selected = available[best] if means[best] - means[original] >= .20 else default
    return selected, values - values[original]
