"""Small statistics helpers: Wilson interval, exact McNemar test."""

import math

from scipy.stats import binomtest, norm


def wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = norm.ppf(0.5 + conf / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test on paired binary outcomes a[i], b[i].

    Only discordant pairs carry information: b10 = a true / b false, b01 = the reverse.
    """
    assert len(a) == len(b)
    b10 = sum(x and not y for x, y in zip(a, b))
    b01 = sum(y and not x for x, y in zip(a, b))
    n = b10 + b01
    p = 1.0 if n == 0 else binomtest(b10, n, 0.5).pvalue
    return dict(b10=b10, b01=b01, p_value=p)
