"""Small statistics helpers: Wilson interval, exact McNemar test, paired difference interval."""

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


def newcombe_paired_diff(a: list[bool], b: list[bool], conf: float = 0.95) -> dict:
    """Interval for mean(a) - mean(b) on paired binary outcomes (Newcombe 1998, method 10).

    Square-and-add: one Wilson interval per proportion, combined with phi, the correlation
    between the two outcomes (continuity-corrected, as in Newcombe and in Fagerland et al.'s
    reference code). Valid near 0 and 1, unlike the Wald interval.
    """
    assert len(a) == len(b)
    n = len(a)
    n11 = sum(x and y for x, y in zip(a, b))
    n12 = sum(x and not y for x, y in zip(a, b))
    n21 = sum(y and not x for x, y in zip(a, b))
    n22 = n - n11 - n12 - n21
    if n == 0:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"))
    k1, k2 = n11 + n12, n11 + n21
    p1, p2 = k1 / n, k2 / n
    l1, u1 = wilson(k1, n, conf)
    l2, u2 = wilson(k2, n, conf)
    margins = k1 * (n - k1) * k2 * (n - k2)
    det = n11 * n22 - n12 * n21
    if margins == 0:
        phi = 0.0
    elif det > n / 2:
        phi = (det - n / 2) / math.sqrt(margins)
    elif det >= 0:
        phi = 0.0
    else:
        phi = det / math.sqrt(margins)
    d = p1 - p2
    lo = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    hi = d + math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1))
    return dict(diff=d, lo=lo, hi=hi)
