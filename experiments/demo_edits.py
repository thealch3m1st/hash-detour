"""Carry two 64-bit integers in each eight-word state and verify every edit."""
import numpy as np
from bounded_edit_round import cpu_carrier, decode_batch, round_state
from carrier_tables import initial


def main():
    rng = np.random.default_rng(42)
    parents = 32
    state = np.tile(initial[:, None], (1, parents))
    changes = []
    for stage in range(64):
        payload = rng.bit_generator.random_raw((2 * parents, 2))
        rolled = round_state(state[None], stage)[0]
        children, decoded = cpu_carrier([state], payload, stage, 64, rng)
        after = children[0]
        before = np.tile(rolled, (1, 2))
        assert np.array_equal(decoded, payload)
        assert np.array_equal(decode_batch(after[None]), payload)
        assert np.array_equal(np.bitwise_count(after), np.bitwise_count(before))
        changes.append(np.bitwise_count(before ^ after).sum(axis=0))
        state = after[:, :parents]
    flips = np.concatenate(changes)
    print(f"Verified {flips.size} edited states across 64 rounds.")
    print(f"Mean changed bits per 256-bit state: {flips.mean():.2f}")


if __name__ == "__main__":
    main()
