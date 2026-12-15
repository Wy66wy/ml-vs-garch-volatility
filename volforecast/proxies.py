"""Ex-post daily variance proxies, in percent squared.

The squared close-to-close return is unbiased but very noisy. Range-based
estimators use the intraday high and low and are far more efficient. As ETFs
trade only during US hours, the overnight return (previous close to open)
is added to the intraday Garman-Klass estimator, so the proxy measures the
same close-to-close variance as the squared return.
"""

import numpy as np

GK_C = 2 * np.log(2) - 1     # Garman and Klass (1980) constant


def squared_return(close):
    return (100 * np.log(close).diff()) ** 2


def parkinson(high, low):
    """Parkinson (1980) intraday variance."""
    return 1e4 * np.log(high / low) ** 2 / (4 * np.log(2))


def garman_klass(open_, high, low, close):
    """Garman and Klass (1980) intraday (open-to-close) variance; never negative."""
    hl = np.log(high / low)
    co = np.log(close / open_)
    return 1e4 * (0.5 * hl ** 2 - GK_C * co ** 2)


def overnight_squared(open_, close):
    """Squared overnight return, previous close to today's open."""
    return (100 * np.log(open_ / close.shift())) ** 2


def close_to_close_gk(open_, high, low, close):
    """Overnight squared return plus intraday Garman-Klass: the main proxy."""
    return overnight_squared(open_, close) + garman_klass(open_, high, low, close)
