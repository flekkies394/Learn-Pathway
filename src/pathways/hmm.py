"""Component (iv): Hidden Markov Models of weekly engagement (RQ2, RQ3).

Design
------
* Fitting: hmmlearn's GaussianHMM (diagonal covariance) as stated in the
  proposal. A self-contained NumPy Baum-Welch implementation is included as
  a fallback (and as a cross-check), so the pipeline runs even where
  hmmlearn cannot be installed.
* Inference is backend-independent and implemented here, vectorised across
  learners with masks for unequal sequence lengths:
    - forward algorithm  -> filtered state probabilities P(s_t | o_1..o_t)
      using *only* weeks observed so far (early detection, no future data);
    - forward-backward   -> smoothed posteriors (training / description);
    - Viterbi            -> most likely complete state path (RQ2).
* Model selection: K in a range, several random initialisations per K
  (local optima), BIC = -2 logL + p ln(n) (Rabiner, 1989; Visser and
  Speekenbrink, 2022).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from .utils import get_logger

log = get_logger("pathways.hmm")

LOG2PI = math.log(2.0 * math.pi)


# --------------------------------------------------------------------------
# Parameters and inference
# --------------------------------------------------------------------------
@dataclass
class HMMParams:
    startprob: np.ndarray   # (K,)
    transmat: np.ndarray    # (K, K)
    means: np.ndarray       # (K, D)
    variances: np.ndarray   # (K, D)

    @property
    def n_states(self) -> int:
        return int(self.startprob.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.means.shape[1])

    def n_free_parameters(self) -> int:
        k, d = self.n_states, self.n_features
        return (k - 1) + k * (k - 1) + 2 * k * d

    def log_emission(self, X: np.ndarray) -> np.ndarray:
        """log N(x | mu_k, diag(var_k)) for X of shape (..., D) -> (..., K)."""
        var = self.variances
        diff = X[..., None, :] - self.means
        return -0.5 * (np.sum(LOG2PI + np.log(var), axis=-1)
                       + np.sum(diff * diff / var, axis=-1))

    def permuted(self, order: np.ndarray) -> "HMMParams":
        order = np.asarray(order)
        return HMMParams(self.startprob[order], self.transmat[np.ix_(order, order)],
                         self.means[order], self.variances[order])

    def to_dict(self) -> dict:
        return {"startprob": self.startprob.tolist(), "transmat": self.transmat.tolist(),
                "means": self.means.tolist(), "variances": self.variances.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "HMMParams":
        return cls(np.asarray(d["startprob"], float), np.asarray(d["transmat"], float),
                   np.asarray(d["means"], float), np.asarray(d["variances"], float))


def pad_sequences(seqs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack variable-length (T_i, D) arrays into (N, T, D) plus a mask."""
    n = len(seqs)
    t_max = max((len(s) for s in seqs), default=0)
    d = seqs[0].shape[1] if n else 0
    X = np.zeros((n, t_max, d))
    mask = np.zeros((n, t_max), dtype=bool)
    for i, s in enumerate(seqs):
        X[i, : len(s)] = s
        mask[i, : len(s)] = True
    return X, mask


def _safe_log(a: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        return np.log(a)


def forward(params: HMMParams, X: np.ndarray, mask: np.ndarray):
    """Log forward variables. Padded steps carry the last valid value.

    Returns (log_alpha (N,T,K), loglik (N,), log_emissions (N,T,K)).
    """
    log_b = params.log_emission(X)
    log_a = _safe_log(params.transmat)
    n, t_max, k = log_b.shape
    la = np.empty((n, t_max, k))
    la[:, 0] = _safe_log(params.startprob)[None, :] + log_b[:, 0]
    for t in range(1, t_max):
        step = logsumexp(la[:, t - 1, :, None] + log_a[None], axis=1) + log_b[:, t]
        la[:, t] = np.where(mask[:, t, None], step, la[:, t - 1])
    loglik = logsumexp(la[:, -1], axis=1) if t_max else np.zeros(n)
    return la, loglik, log_b


def filtered_probabilities(params: HMMParams, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """P(state_t | observations up to t) - the forward-algorithm estimate
    used for early detection. Shape (N, T, K); padded steps are NaN."""
    la, _, _ = forward(params, X, mask)
    p = np.exp(la - logsumexp(la, axis=2, keepdims=True))
    p[~mask] = np.nan
    return p


def backward(params: HMMParams, log_b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    log_a = _safe_log(params.transmat)
    n, t_max, k = log_b.shape
    lb = np.zeros((n, t_max, k))
    for t in range(t_max - 2, -1, -1):
        step = logsumexp(log_a[None] + (log_b[:, t + 1] + lb[:, t + 1])[:, None, :], axis=2)
        lb[:, t] = np.where(mask[:, t + 1, None], step, 0.0)
    return lb


def viterbi(params: HMMParams, X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Most likely state path per sequence; padded positions are -1."""
    log_b = params.log_emission(X)
    log_a = _safe_log(params.transmat)
    n, t_max, k = log_b.shape
    if t_max == 0:
        return np.zeros((n, 0), dtype=int)
    delta = _safe_log(params.startprob)[None, :] + log_b[:, 0]
    psi = np.zeros((n, t_max, k), dtype=int)
    ident = np.arange(k)
    for t in range(1, t_max):
        scores = delta[:, :, None] + log_a[None]          # (N, K_from, K_to)
        best_prev = scores.argmax(axis=1)                 # (N, K_to)
        new_delta = scores.max(axis=1) + log_b[:, t]
        valid = mask[:, t, None]
        psi[:, t] = np.where(valid, best_prev, ident[None, :])
        delta = np.where(valid, new_delta, delta)
    path = np.zeros((n, t_max), dtype=int)
    path[:, -1] = delta.argmax(axis=1)
    rows = np.arange(n)
    for t in range(t_max - 1, 0, -1):
        path[:, t - 1] = psi[rows, t, path[:, t]]
    path[~mask] = -1
    return path


def decode_batched(params: HMMParams, seqs: list[np.ndarray], batch: int = 3000):
    """Viterbi paths, filtered probabilities and log-likelihoods, computed in
    batches to bound memory. Returns lists aligned with `seqs`."""
    paths, filt, lls = [], [], []
    for b in range(0, len(seqs), batch):
        chunk = seqs[b:b + batch]
        X, mask = pad_sequences(chunk)
        v = viterbi(params, X, mask)
        f = filtered_probabilities(params, X, mask)
        _, ll, _ = forward(params, X, mask)
        for i, s in enumerate(chunk):
            n = len(s)
            paths.append(v[i, :n])
            filt.append(f[i, :n])
            lls.append(float(ll[i]))
    return paths, filt, lls


def total_loglik(params: HMMParams, seqs: list[np.ndarray], batch: int = 3000) -> float:
    total = 0.0
    for b in range(0, len(seqs), batch):
        X, mask = pad_sequences(seqs[b:b + batch])
        total += float(forward(params, X, mask)[1].sum())
    return total


# --------------------------------------------------------------------------
# Fitting backends
# --------------------------------------------------------------------------
class NumpyGaussianHMM:
    """Baum-Welch for a diagonal-covariance Gaussian HMM (vectorised)."""

    def __init__(self, n_states: int, n_iter: int = 100, tol: float = 1e-2,
                 min_covar: float = 1e-3, random_state: int = 0):
        self.k, self.n_iter, self.tol = n_states, n_iter, tol
        self.min_covar, self.seed = min_covar, random_state
        self.params: HMMParams | None = None
        self.converged = False
        self.history: list[float] = []

    def _init(self, X: np.ndarray, mask: np.ndarray) -> HMMParams:
        from sklearn.cluster import KMeans
        rng = np.random.default_rng(self.seed)
        obs = X[mask]
        if len(obs) > 50_000:
            obs = obs[rng.choice(len(obs), 50_000, replace=False)]
        km = KMeans(n_clusters=self.k, n_init=1, random_state=self.seed).fit(obs)
        means = km.cluster_centers_
        var = np.tile(obs.var(axis=0) + self.min_covar, (self.k, 1))
        start = rng.dirichlet(np.ones(self.k) * 5)
        trans = 0.6 * np.eye(self.k) + 0.4 * rng.dirichlet(np.ones(self.k), size=self.k)
        trans /= trans.sum(axis=1, keepdims=True)
        return HMMParams(start, trans, means, var)

    def fit(self, seqs: list[np.ndarray]) -> "NumpyGaussianHMM":
        X, mask = pad_sequences(seqs)
        p = self._init(X, mask)
        prev = -np.inf
        maskf = mask.astype(float)
        for _ in range(self.n_iter):
            la, ll, log_b = forward(p, X, mask)
            lb = backward(p, log_b, mask)
            total = float(ll.sum())
            self.history.append(total)
            # E-step
            gamma = np.exp(la + lb - ll[:, None, None]) * maskf[:, :, None]
            log_a = _safe_log(p.transmat)
            xi = np.zeros((self.k, self.k))
            for t in range(X.shape[1] - 1):
                both = (mask[:, t] & mask[:, t + 1]).astype(float)
                if not both.any():
                    continue
                lx = (la[:, t, :, None] + log_a[None]
                      + (log_b[:, t + 1] + lb[:, t + 1])[:, None, :] - ll[:, None, None])
                xi += np.einsum("n,nij->ij", both, np.exp(lx))
            # M-step
            start = gamma[:, 0].sum(axis=0) + 1e-10
            trans = xi + 1e-10
            w = gamma.sum(axis=(0, 1))[:, None] + 1e-10
            means = np.einsum("ntk,ntd->kd", gamma, X) / w
            sq = np.einsum("ntk,ntkd->kd", gamma, (X[:, :, None, :] - means[None, None]) ** 2)
            var = sq / w + self.min_covar
            p = HMMParams(start / start.sum(), trans / trans.sum(axis=1, keepdims=True), means, var)
            if total - prev < self.tol:
                self.converged = True
                break
            prev = total
        self.params = p
        return self


def _fit_hmmlearn(seqs, k, seed, n_iter, tol, min_covar) -> tuple[HMMParams, bool]:
    from hmmlearn.hmm import GaussianHMM
    X = np.concatenate(seqs)
    lengths = [len(s) for s in seqs]
    model = GaussianHMM(n_components=k, covariance_type="diag", n_iter=n_iter,
                        tol=tol, min_covar=min_covar, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, lengths)
    cov = np.asarray(model.covars_)
    var = np.array([np.diag(c) for c in cov]) if cov.ndim == 3 else cov
    params = HMMParams(np.asarray(model.startprob_, float), np.asarray(model.transmat_, float),
                       np.asarray(model.means_, float), np.maximum(var, min_covar))
    return params, bool(model.monitor_.converged)


def hmmlearn_available() -> bool:
    try:
        import hmmlearn  # noqa: F401
        return True
    except Exception:
        return False


def fit_hmm(seqs: list[np.ndarray], k: int, seed: int, cfg: dict,
            backend: str) -> tuple[HMMParams, bool, str]:
    hc = cfg["hmm"]
    if backend == "hmmlearn" and hmmlearn_available():
        try:
            p, conv = _fit_hmmlearn(seqs, k, seed, int(hc["n_iter"]), float(hc["tol"]),
                                    float(hc["min_covar"]))
            return p, conv, "hmmlearn"
        except Exception as exc:  # pragma: no cover
            log.warning("hmmlearn failed for K=%d (%s); using NumPy backend", k, exc)
    m = NumpyGaussianHMM(k, int(hc["n_iter"]), float(hc["tol"]), float(hc["min_covar"]), seed)
    m.fit(seqs)
    return m.params, m.converged, "numpy"


def select_model(seqs: list[np.ndarray], cfg: dict, seed: int, on_k=None):
    """Fit K = min..max with several initialisations; choose K by BIC.

    Returns (chosen params, selection table, backend used).
    """
    hc = cfg["hmm"]
    k_min, k_max = hc["state_range"]
    n_obs = int(sum(len(s) for s in seqs))
    rows, best_by_k = [], {}
    backend_used = hc["backend"]
    ks = list(range(int(k_min), int(k_max) + 1))
    for ki, k in enumerate(ks):
        if on_k:
            on_k(ki / len(ks), f"fitting K = {k} states ({ki + 1} of {len(ks)})")
        best = None
        for r in range(int(hc["n_init"])):
            params, conv, backend_used = fit_hmm(seqs, k, seed + 101 * k + r, cfg, hc["backend"])
            ll = total_loglik(params, seqs)
            if best is None or ll > best[1]:
                best = (params, ll, conv)
        params, ll, conv = best
        p = params.n_free_parameters()
        rows.append({"n_states": k, "loglik": ll, "n_params": p,
                     "bic": -2 * ll + p * math.log(n_obs), "aic": -2 * ll + 2 * p,
                     "converged": conv})
        best_by_k[k] = params
        log.info("  K=%d  logL=%.1f  BIC=%.1f", k, ll, rows[-1]["bic"])

    import pandas as pd
    table = pd.DataFrame(rows)
    k_bic = int(table.loc[table["bic"].idxmin(), "n_states"])
    rule = hc.get("selection", "bic")
    if rule == "fixed":
        chosen = int(hc["fixed_n_states"])
    elif rule == "bic_elbow":
        tol = float(hc.get("elbow_tolerance", 0.02))
        bic = table.set_index("n_states")["bic"]
        chosen = int(bic.index[-1])
        for k in bic.index[:-1]:
            nxt = bic.get(k + 1)
            if nxt is not None and (bic[k] - nxt) / abs(bic[k]) < tol:
                chosen = int(k)
                break
    else:
        chosen = k_bic
    chosen = max(int(k_min), min(int(k_max), chosen))
    table["chosen"] = table["n_states"] == chosen
    table["lowest_bic"] = table["n_states"] == k_bic
    return best_by_k[chosen], table, backend_used


# --------------------------------------------------------------------------
# Interpretation
# --------------------------------------------------------------------------
def engagement_index(params: HMMParams, feature_cols: list[str]) -> np.ndarray:
    """Overall engagement level of each state (higher = more engaged)."""
    m = params.means
    click_idx = [i for i, c in enumerate(feature_cols) if c.startswith("clicks_")]
    act_idx = [i for i, c in enumerate(feature_cols) if c == "active_days"]
    clicks = m[:, click_idx].sum(axis=1) if click_idx else np.zeros(len(m))
    active = m[:, act_idx].sum(axis=1) / 7.0 if act_idx else np.zeros(len(m))
    c_norm = clicks / (np.abs(clicks).max() or 1.0)
    return c_norm + active


def order_by_engagement(params: HMMParams, feature_cols: list[str]) -> tuple[HMMParams, np.ndarray]:
    order = np.argsort(-engagement_index(params, feature_cols))
    return params.permuted(order), order


def label_states(params: HMMParams, feature_cols: list[str]) -> list[dict]:
    """Descriptive labels from emission profiles (states already ordered).

    Labels describe *observed activity patterns*, not psychological states,
    to avoid over-labelling (Fan et al., 2022).
    """
    k = params.n_states
    m = params.means
    names = feature_cols
    clicks = {c: np.expm1(np.clip(m[:, i], 0, None)) for i, c in enumerate(names)
              if c.startswith("clicks_")}
    total = sum(clicks.values()) if clicks else np.zeros(k)
    active = m[:, names.index("active_days")] if "active_days" in names else np.full(k, np.nan)
    share = {c: v / np.where(total > 0, total, 1) for c, v in clicks.items()}
    mean_share = {c: float(np.mean(v)) for c, v in share.items()}

    ladder = ["Regular, high engagement", "Steady, moderate engagement",
              "Moderate, uneven engagement", "Light, intermittent engagement",
              "Low, sporadic activity", "Occasional, brief visits"]
    n_mid = max(k - 2, 0)
    mid_names = ([ladder[int(round(i))] for i in np.linspace(1, 4, n_mid)] if n_mid <= 4
                 else [ladder[int(round(i))] for i in np.linspace(0, len(ladder) - 1, n_mid)])
    labels, used = [], {}
    for s in range(k):
        quiz = share.get("clicks_Quiz", np.zeros(k))[s]
        forum = share.get("clicks_Forum", np.zeros(k))[s]
        if s == 0:
            name = "Intensive, broad engagement"
        elif s == k - 1:
            name = ("Minimal or no activity" if (np.isnan(active[s]) or active[s] < 0.6)
                    else "Low, sporadic activity")
        elif quiz > 1.5 * mean_share.get("clicks_Quiz", 1) and quiz > 0.15:
            name = "Assessment-focused bursts"
        elif forum > 1.5 * mean_share.get("clicks_Forum", 1) and forum > 0.12:
            name = "Discussion-oriented engagement"
        else:
            name = mid_names[s - 1]
        used[name] = used.get(name, 0) + 1
        if used[name] > 1:
            name = f"{name} ({used[name]})"
        labels.append({
            "state": s, "label": name,
            "typical_weekly_clicks": float(total[s]),
            "typical_active_days": float(active[s]) if not np.isnan(active[s]) else None,
            "description": _describe(s, total[s], active[s], share),
        })
    return labels


def _describe(s: int, total: float, active: float, share: dict) -> str:
    parts = [f"about {total:,.0f} clicks per week"]
    if not np.isnan(active):
        parts.append(f"active on about {active:.1f} days")
    mix = sorted(((c.replace("clicks_", ""), v[s]) for c, v in share.items()),
                 key=lambda x: -x[1])[:2]
    if total > 1:
        parts.append("mostly " + " and ".join(f"{n} ({v:.0%})" for n, v in mix))
    return "Typical week: " + ", ".join(parts) + "."


def low_engagement_states(k: int, fraction: float) -> list[int]:
    """States ranked in the lower part of the engagement ordering."""
    start = int(math.ceil(k * fraction))
    start = min(max(start, 1), k - 1)
    return list(range(start, k))
