from injmech.stats import mcnemar, wilson


def test_wilson_known_value():
    lo, hi = wilson(8, 10)  # reference: 0.490 - 0.943
    assert abs(lo - 0.4902) < 1e-3 and abs(hi - 0.9433) < 1e-3


def test_wilson_bounds():
    assert wilson(0, 20)[0] == 0.0 and wilson(20, 20)[1] == 1.0


def test_mcnemar_counts_only_discordant_pairs():
    a = [True] * 10 + [False] * 5
    b = [True] * 5 + [False] * 10
    r = mcnemar(a, b)
    assert (r["b10"], r["b01"]) == (5, 0)
    assert abs(r["p_value"] - 0.0625) < 1e-9  # 2 * 0.5**5
