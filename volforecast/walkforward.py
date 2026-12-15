"""Helpers for out-of-sample (walk-forward) forecasting.

Day index t has a forecast that may only use information up to day t-1.
Models are re-estimated at the start of each block of `refit` days on the
previous `we` days and then kept fixed for the rest of the block.
"""


def blocks(n_obs, we, refit):
    """Yield (t0, t1): estimate on [t0 - we, t0), forecast days [t0, t1)."""
    for t0 in range(we, n_obs, refit):
        yield t0, min(t0 + refit, n_obs)
