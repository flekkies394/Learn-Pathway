"""Component (iv): HMM inference correctness and model selection."""
import numpy as np

from pathways.hmm import (HMMParams, NumpyGaussianHMM, backward, filtered_probabilities, forward,
                          label_states, low_engagement_states, order_by_engagement, pad_sequences,
                          select_model, viterbi)

TRUE = HMMParams(np.array([0.6, 0.3, 0.1]),
                 np.array([[0.8, 0.15, 0.05], [0.1, 0.8, 0.1], [0.05, 0.1, 0.85]]),
                 np.array([[5.0, 5.0], [2.0, 3.0], [0.0, 0.2]]), np.full((3, 2), 0.4))


def _sample(n=300, seed=0):
    rng = np.random.default_rng(seed)
    seqs = []
    for _ in range(n):
        s, xs = rng.choice(3, p=TRUE.startprob), []
        for _ in range(rng.integers(5, 25)):
            xs.append(rng.normal(TRUE.means[s], np.sqrt(TRUE.variances[s])))
            s = rng.choice(3, p=TRUE.transmat[s])
        seqs.append(np.array(xs))
    return seqs


def test_forward_filter_equals_posterior_at_last_step():
    seqs = _sample(50)
    X, mask = pad_sequences(seqs)
    f = filtered_probabilities(TRUE, X, mask)
    la, ll, lb_ = forward(TRUE, X, mask)
    post = np.exp(la + backward(TRUE, lb_, mask) - ll[:, None, None])
    last = mask.sum(1) - 1
    rows = np.arange(len(seqs))
    assert np.allclose(f[rows, last], post[rows, last])
    assert np.allclose(np.nansum(f, axis=2)[mask], 1.0)


def test_filtered_probabilities_ignore_future_weeks():
    """Leakage guard: the estimate at week t must not change if later weeks change."""
    seqs = _sample(20, seed=3)
    X, mask = pad_sequences(seqs)
    f1 = filtered_probabilities(TRUE, X, mask)
    X2 = X.copy()
    X2[:, 4:] = 99.0
    f2 = filtered_probabilities(TRUE, X2, mask)
    assert np.allclose(f1[:, :4][mask[:, :4]], f2[:, :4][mask[:, :4]])


def test_viterbi_pads_and_recovers_states():
    seqs = _sample(30, seed=5)
    X, mask = pad_sequences(seqs)
    v = viterbi(TRUE, X, mask)
    assert (v[~mask] == -1).all()
    assert v[mask].min() >= 0 and v[mask].max() <= 2


def test_numpy_em_recovers_parameters():
    m = NumpyGaussianHMM(3, n_iter=100, tol=1e-3, random_state=1).fit(_sample(400))
    p, _ = order_by_engagement(m.params, ["clicks_a", "active_days"])
    assert np.allclose(p.means, TRUE.means, atol=0.3)
    assert np.allclose(np.diag(p.transmat), np.diag(TRUE.transmat), atol=0.08)


def test_model_selection_and_labels(cfg):
    params, table, backend = select_model(_sample(200), cfg, seed=0)
    assert set(table["n_states"]) == {2, 3}
    assert table["chosen"].sum() == 1
    assert (table["bic"] > 0).all()
    p, _ = order_by_engagement(params, ["clicks_Content", "active_days"])
    labels = label_states(p, ["clicks_Content", "active_days"])
    names = [l["label"] for l in labels]
    assert len(set(names)) == len(names)


def test_low_engagement_states():
    assert low_engagement_states(5, 0.6) == [3, 4]
    assert low_engagement_states(2, 0.6) == [1]
