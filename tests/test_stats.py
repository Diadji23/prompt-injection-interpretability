from injmech.stats import mcnemar, newcombe_paired_diff, wilson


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


def _paired(n11, n12, n21, n22):
    """Expand a paired 2x2 table into outcome lists (rows = a, columns = b)."""
    a = [True] * (n11 + n12) + [False] * (n21 + n22)
    b = [True] * n11 + [False] * n12 + [True] * n21 + [False] * n22
    return a, b


def test_newcombe_matches_reference_code():
    # cavo_2012 table and output from the tests of Fagerland's R package contingencytables:
    # estimate -0.0621, 95% CI -0.1186 to -0.0046.
    r = newcombe_paired_diff(*_paired(59, 6, 16, 80))
    assert abs(r["diff"] - (-0.0621)) < 1e-4
    assert abs(r["lo"] - (-0.1186)) < 1e-4 and abs(r["hi"] - (-0.0046)) < 1e-4


def test_newcombe_tiny_table():
    # Same reference tests: table [[1, 0], [0, 1]] gives 0.0000, CI -0.5734 to 0.5734.
    r = newcombe_paired_diff(*_paired(1, 0, 0, 1))
    assert r["diff"] == 0 and abs(r["lo"] + 0.5734) < 1e-4 and abs(r["hi"] - 0.5734) < 1e-4


def test_newcombe_stays_inside_bounds():
    r = newcombe_paired_diff(*_paired(40, 0, 0, 0))  # all true twice: no difference
    assert r["diff"] == 0 and -1 <= r["lo"] <= 0 <= r["hi"] <= 1
