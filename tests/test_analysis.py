import numpy as np
import pandas as pd
import pytest

from moptune.analysis import analyse, hypervolume, normalise, pareto_mask, scores, weight_stability


def brute_pareto(D):
    n = len(D)
    return np.array([not any(np.all(D[j] <= D[i]) and np.any(D[j] < D[i]) for j in range(n))
                     for i in range(n)])


@pytest.mark.parametrize("seed", range(5))
def test_pareto_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    D = rng.random((300, 3))
    D[:20] = np.round(D[:20], 1)            # include ties / duplicates
    assert np.array_equal(pareto_mask(D), brute_pareto(D))


def test_duplicates_on_front_are_kept():
    D = np.array([[0, 1.0], [0, 1.0], [1, 0.0], [1, 1]])
    assert pareto_mask(D).tolist() == [True, True, True, False]


def test_normalise_maps_front_to_unit_range():
    D = np.array([[1.0, 5.0], [2.0, 3.0], [3.0, 1.0], [4.0, 6.0]])
    mask = pareto_mask(D)
    N, lo, hi = normalise(D, mask)
    assert lo.tolist() == [1, 1] and hi.tolist() == [3, 5]
    assert np.allclose(N[mask].min(0), 0) and np.allclose(N[mask].max(0), 1)


def test_scores_and_concave_front_behaviour():
    # quarter circle (concave front for minimisation): weighted sum prefers the corners,
    # Chebyshev prefers the balanced point
    t = np.linspace(0, np.pi / 2, 101)
    N = np.column_stack([np.cos(t), np.sin(t)])          # unit circle: concave for minimisation
    S = scores(N)
    assert abs(N[S["augCheb"].argmin()][0] - N[S["augCheb"].argmin()][1]) < 0.02
    assert min(N[S["L1"].argmin()]) < 1e-9               # a corner


def test_weight_stability_sums_to_one():
    rng = np.random.default_rng(1)
    p = weight_stability(rng.random((50, 3)), n_draws=1000)
    assert p.shape == (50,) and np.isclose(p.sum(), 1)


def test_hypervolume_single_point():
    assert np.isclose(hypervolume(np.zeros((1, 3)), ref=1.1), 1.1 ** 3)
    assert hypervolume(np.full((1, 3), 2.0)) == 0.0


def test_analyse_directions_and_recommendation(cfg):
    # three configurations on a known front; the balanced one must be recommended
    df = pd.DataFrame({"a": [0.1, 0.2, 0.3, 0.9], "b": [0.1, 0.2, 0.3, 0.9], "c": [0.5] * 4,
                       "f1": [0.0, 0.5, 1.0, 1.0], "quality": [0.0, 0.5, 1.0, 0.4],  # maximise
                       "f3": [0.5, 0.5, 0.5, 0.9]})
    res = analyse(cfg, df, n_draws=500)
    assert res.front.shape[0] == 3                   # last row dominated
    assert res.recommendation["best"]["parameters"]["a"] == 0.2
    assert np.allclose(res.table["d_quality"], 1 - df["quality"])
    assert res.recommendation["near_optimal"]["n"] >= 1
