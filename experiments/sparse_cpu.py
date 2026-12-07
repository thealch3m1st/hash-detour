"""CPU references for sparse independent-set circuits."""
import numpy as np
REPLAY_SEED = 140314
def feasible_basis(neighbors):
    labels = np.array([0], np.int64)
    for q, mask in enumerate(neighbors):
        labels = np.r_[labels, labels[(labels & mask) == 0] | (1 << q)]
    pairs = []
    for q, mask in enumerate(neighbors):
        left = np.flatnonzero((labels & (int(mask) | (1 << q))) == 0)
        right = np.searchsorted(labels, labels[left] | (1 << q))
        assert np.array_equal(labels[right], labels[left] | (1 << q))
        pairs.append((left, right))
    return labels, pairs


def sparse_evolve(values, pairs, layers):
    amp = np.zeros(len(values), np.complex128)
    amp[0] = 1
    phases = {g: np.exp(-1j * np.pi * g * values / 16) for g, _ in layers}
    for gamma, beta in layers:
        amp *= phases[gamma]
        c, s = np.cos(beta * np.pi / 32), -1j * np.sin(beta * np.pi / 32)
        for left, right in pairs:
            a, b = amp[left], amp[right]
            amp[left], amp[right] = c * a + s * b, c * b + s * a
    return amp
