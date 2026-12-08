"""Independent scalar traceback for the recovered three-state SW recurrence."""
import numpy as np


def decode_reference(similarity, gap, opening):
    x = np.asarray(similarity, dtype=float)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError('Need a finite matrix with at least two residues per structure.')
    if not np.isfinite([gap, opening]).all():
        raise ValueError('Gap parameters must be finite.')
    n, m = x.shape
    h = np.full((n - 1, m - 1, 3), -np.inf)
    previous = np.full(h.shape, -1, dtype=np.int8)
    for i in range(n - 1):
        for j in range(m - 1):
            choices = [*h[i - 1, j - 1], 0.] if i and j else [-np.inf] * 3 + [0.]
            state = int(np.argmax(choices))
            h[i, j, 0] = choices[state] + x[i, j]
            previous[i, j, 0] = state
            if j:
                choices = [h[i, j - 1, 0] + opening, h[i, j - 1, 1] + gap]
                state = int(np.argmax(choices))
                h[i, j, 1], previous[i, j, 1] = choices[state], state
            if i:
                choices = h[i - 1, j] + [opening, opening, gap]
                state = int(np.argmax(choices))
                h[i, j, 2], previous[i, j, 2] = choices[state], state
    final = h + x[1:, 1:, None]
    i, j, state = np.unravel_index(np.argmax(final), final.shape)
    score = float(final[i, j, state])
    pairs = [(i + 1, j + 1)]
    while True:
        prior = previous[i, j, state]
        if state == 0:
            pairs.append((i, j))
            if prior == 3:
                break
            i, j = i - 1, j - 1
        elif state == 1:
            j -= 1
        else:
            i -= 1
        state = int(prior)
        if i < 0 or j < 0 or state < 0:
            raise AssertionError('Invalid traceback.')
    pairs.reverse()
    return score, np.asarray(pairs, dtype=int)
