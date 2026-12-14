"""Apply a geometric constraint after the opening tree has evaluated every box."""

import numpy as np


def supported_base(boxes, widths, means, default):
    """Limit nominal overhang to 2.5 mm per side, retaining the usual switch margin."""
    widths = np.asarray(widths)
    eligible = widths >= widths.max() - 0.005 - 1e-9
    baseline = boxes.index(default)
    if not eligible[baseline]:
        raise ValueError("Expected the default opening box to be a widest support")
    winner = int(np.argmax(np.where(eligible, means, -np.inf)))
    return boxes[winner] if means[winner] - means[baseline] >= .20 else default
