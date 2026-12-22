"""Deterministic global draws, independent of worker count and DDP rank."""

import numpy as np


class WindowSampler:
    """Reserve QA stop positives first. Boost only turns in the remaining pool.

    A turn has its ordinary entry plus ``turn_extra`` additional entries. Drawing
    by index avoids materializing repeated samples or decoding any frames here.
    """

    def __init__(self, episodes, kind, seed, stop_fraction, turn_extra):
        if kind not in ('qa', 'va') or not 0 <= stop_fraction <= 1 or turn_extra < 0:
            raise ValueError('Invalid route or sampling parameters')
        self.seed = seed
        self.qa = kind == 'qa'
        self.stop_fraction = stop_fraction if self.qa else 0.0
        self.turn_extra = turn_extra
        turn = np.concatenate([e.plan_labels for e in episodes]) != 0
        positive = np.zeros(len(turn), dtype=bool)
        if self.qa:
            offset = 0
            for e in episodes:
                positive[offset + e.stop_start:offset + e.n_frames] = True
                offset += e.n_frames
        self.stops = np.flatnonzero(positive)
        self.regular = np.flatnonzero(~positive)
        self.turns = np.flatnonzero(turn & ~positive)
        self.mass = len(self.regular) + turn_extra * len(self.turns)
        if not self.mass and self.stop_fraction < 1:
            raise ValueError('No non-stop windows available for the requested sampling ratio')

    def draw(self, index):
        # Each group of four global QA draws gets exactly one positive by
        # default. Shuffle within the group so positives rotate across ranks.
        block, pos = divmod(index, 4)
        rng = np.random.default_rng([self.seed, int(self.qa), 2, block])
        quota = round((block + 1) * 4 * self.stop_fraction) - round(block * 4 * self.stop_fraction)
        positive = self.qa and rng.permutation(4)[pos] < quota
        rng = np.random.default_rng([self.seed, int(self.qa), 3, index])
        if positive:
            return int(self.stops[rng.integers(len(self.stops))])
        slot = int(rng.integers(self.mass))
        if slot < len(self.regular):
            return int(self.regular[slot])
        return int(self.turns[(slot - len(self.regular)) % len(self.turns)])
