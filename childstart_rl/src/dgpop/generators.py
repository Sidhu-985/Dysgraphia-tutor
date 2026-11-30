"""Profile generators (per-group conditional models over the z-score feature vector).

G0 IndependentMarginals  - negative control (destroys correlation)
G1 ShrunkGaussian        - Ledoit-Wolf Gaussian
G2 GMMGenerator          - Gaussian mixture, K / covariance chosen by FIT-only CV
G3 GaussianCopula        - KDE-smoothed marginals + shrunk Gaussian copula
G4 VAEGenerator          - small VAE (ABLATION only)
All expose fit(X) -> self, sample(n, rng) -> (n, d), logpdf(X) -> (n,) (VAE: None).
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
from scipy import stats
from scipy.special import ndtr, ndtri
from sklearn.covariance import LedoitWolf
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold

log = logging.getLogger("dgpop")
CLIP = 5.0


class IndependentMarginals:
    name = "G0_independent"

    def __init__(self, bw_factor: float = 1.0):
        self.bw_factor = bw_factor

    def fit(self, X):
        self.X = np.asarray(X, float)
        n, d = self.X.shape
        self.bw = self.bw_factor * self.X.std(0, ddof=1) * n ** (-1 / 5)         # Scott, 1-D
        return self

    def sample(self, n, rng):
        idx = rng.integers(0, len(self.X), (n, self.X.shape[1]))
        out = np.take_along_axis(self.X, idx, axis=0) + rng.normal(size=(n, self.X.shape[1])) * self.bw
        return np.clip(out, -CLIP, CLIP)

    def logpdf(self, X):
        X = np.asarray(X, float)
        lp = np.zeros(len(X))
        for j in range(X.shape[1]):
            k = stats.norm.pdf((X[:, [j]] - self.X[None, :, j]) / self.bw[j]) / self.bw[j]
            lp += np.log(np.maximum(k.mean(1), 1e-300))
        return lp


class ShrunkGaussian:
    name = "G1_shrunk_gaussian"

    def fit(self, X):
        X = np.asarray(X, float)
        lw = LedoitWolf().fit(X)
        self.mu, self.cov, self.shrinkage = lw.location_, lw.covariance_, float(lw.shrinkage_)
        self.rv = stats.multivariate_normal(self.mu, self.cov, allow_singular=False)
        return self

    def sample(self, n, rng):
        return np.clip(rng.multivariate_normal(self.mu, self.cov, size=n), -CLIP, CLIP)

    def logpdf(self, X):
        return self.rv.logpdf(np.asarray(X, float))


class GMMGenerator:
    name = "G2_gmm"

    def __init__(self, k=2, cov="full", reg_covar=0.05, seed=0):
        self.k, self.cov, self.reg, self.seed = k, cov, reg_covar, seed

    def fit(self, X):
        X = np.asarray(X, float)
        self.m = GaussianMixture(self.k, covariance_type=self.cov, reg_covar=self.reg, n_init=5, random_state=self.seed, max_iter=500).fit(X)
        return self

    def sample(self, n, rng):
        # sklearn uses its own RNG; draw with a seed derived from rng so runs are reproducible
        self.m.random_state = int(rng.integers(0, 2**31 - 1))
        return np.clip(self.m.sample(n)[0], -CLIP, CLIP)

    def logpdf(self, X):
        return self.m.score_samples(np.asarray(X, float))


class _Marginal:
    """Gaussian-KDE marginal with grid CDF / inverse CDF (monotone interpolation)."""

    def __init__(self, x, bw_factor=1.0, ngrid=600):
        x = np.asarray(x, float)
        sd = x.std(ddof=1)
        self.h = bw_factor * sd * len(x) ** (-1 / 5)
        self.x = x
        lo, hi = x.min() - 4 * self.h, x.max() + 4 * self.h
        self.grid = np.linspace(lo, hi, ngrid)
        pdf = self._pdf_grid(self.grid)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (pdf[1:] + pdf[:-1]) * np.diff(self.grid))])
        self.cdf = cdf / cdf[-1]
        self.pdf_grid = pdf / cdf[-1] if cdf[-1] > 0 else pdf

    def _pdf_grid(self, g):
        return stats.norm.pdf((g[:, None] - self.x[None, :]) / self.h).mean(1) / self.h

    def pdf(self, v):
        return np.maximum(np.interp(v, self.grid, self.pdf_grid, left=1e-12, right=1e-12), 1e-12)

    def cdf_at(self, v):
        return np.clip(np.interp(v, self.grid, self.cdf), 1e-6, 1 - 1e-6)

    def ppf(self, u):
        return np.interp(u, self.cdf, self.grid)


class GaussianCopula:
    name = "G3_gaussian_copula"

    def __init__(self, shrink=0.2, bw_factor=1.0):
        self.shrink, self.bw_factor = shrink, bw_factor

    def fit(self, X):
        X = np.asarray(X, float)
        self.marg = [_Marginal(X[:, j], self.bw_factor) for j in range(X.shape[1])]
        Z = self._to_normal(X)
        R = np.corrcoef(Z, rowvar=False)
        R = (1 - self.shrink) * R + self.shrink * np.eye(R.shape[0])
        w, V = np.linalg.eigh(R)
        w = np.maximum(w, 1e-6)
        R = (V * w) @ V.T
        dg = np.sqrt(np.diag(R))
        self.R = R / np.outer(dg, dg)
        self.Rinv = np.linalg.inv(self.R)
        self.logdet = float(np.linalg.slogdet(self.R)[1])
        self.chol = np.linalg.cholesky(self.R)
        return self

    def _to_normal(self, X):
        return np.column_stack([ndtri(m.cdf_at(X[:, j])) for j, m in enumerate(self.marg)])

    def sample(self, n, rng):
        Z = rng.normal(size=(n, self.R.shape[0])) @ self.chol.T
        U = ndtr(Z)
        return np.clip(np.column_stack([m.ppf(U[:, j]) for j, m in enumerate(self.marg)]), -CLIP, CLIP)

    def logpdf(self, X):
        X = np.asarray(X, float)
        Z = self._to_normal(X)
        quad = np.einsum("ij,jk,ik->i", Z, self.Rinv - np.eye(self.R.shape[0]), Z)
        lc = -0.5 * self.logdet - 0.5 * quad
        lm = sum(np.log(m.pdf(X[:, j])) for j, m in enumerate(self.marg))
        return lc + lm


class VAEGenerator:
    """Small VAE, ABLATION only (n ~ 100 per group: expected to be weaker than G2/G3)."""
    name = "G4_vae"

    def __init__(self, hidden=32, latent=5, epochs=1500, lr=3e-3, beta=1.0, seed=0):
        self.h, self.l, self.epochs, self.lr, self.beta, self.seed = hidden, latent, epochs, lr, beta, seed

    def fit(self, X):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        X = torch.tensor(np.asarray(X, float), dtype=torch.float32)
        d = X.shape[1]
        self.enc = nn.Sequential(nn.Linear(d, self.h), nn.Tanh(), nn.Linear(self.h, 2 * self.l))
        self.dec = nn.Sequential(nn.Linear(self.l, self.h), nn.Tanh(), nn.Linear(self.h, d))
        self.log_sx = nn.Parameter(torch.zeros(d))
        opt = torch.optim.Adam(list(self.enc.parameters()) + list(self.dec.parameters()) + [self.log_sx], lr=self.lr, weight_decay=1e-3)
        for _ in range(self.epochs):
            mu, lv = self.enc(X).chunk(2, dim=1)
            zz = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
            rec = self.dec(zz)
            nll = (0.5 * ((X - rec) / torch.exp(self.log_sx)) ** 2 + self.log_sx).sum(1).mean()
            kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
            loss = nll + self.beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        return self

    def sample(self, n, rng):
        import torch
        g = torch.Generator().manual_seed(int(rng.integers(0, 2**31 - 1)))
        with torch.no_grad():
            zz = torch.randn(n, self.l, generator=g)
            x = self.dec(zz) + torch.randn(n, self.dec[-1].out_features, generator=g) * torch.exp(self.log_sx)
        return np.clip(x.numpy().astype(float), -CLIP, CLIP)

    def logpdf(self, X):
        return None


# ------------------------------------------------------------------ CV model selection (FIT only)
def cv_logpdf(make, X, folds=5, repeats=2, seed=0) -> float:
    """Mean held-out log density (per sample) over repeated K-fold CV."""
    X = np.asarray(X, float)
    vals = []
    for r in range(repeats):
        for tr, te in KFold(folds, shuffle=True, random_state=seed + r).split(X):
            try:
                m = make().fit(X[tr])
                lp = m.logpdf(X[te])
                vals.append(float(np.mean(np.maximum(lp, -1e4))))
            except Exception as e:                       # singular fits etc. count as failures, not as silent passes
                log.debug("CV fold failed (%s): %s", make().name, e)
                vals.append(-1e4)
    return float(np.mean(vals))


def select_gmm(X, cfg, seed=0):
    g = cfg["grids"]
    rows = []
    for k, cov in itertools.product(g["gmm_k"], g["gmm_cov"]):
        s = cv_logpdf(lambda: GMMGenerator(k, cov, g["gmm_reg_covar"], seed), X, cfg["cv"]["folds"], cfg["cv"]["repeats"], seed)
        rows.append({"model": "G2_gmm", "k": k, "cov": cov, "cv_logpdf": s})
    best = max(rows, key=lambda r: r["cv_logpdf"])
    return GMMGenerator(best["k"], best["cov"], g["gmm_reg_covar"], seed), rows, best


def select_copula(X, cfg, seed=0):
    g = cfg["grids"]
    rows = []
    for sh, bw in itertools.product(g["copula_shrink"], g["copula_bw_factor"]):
        s = cv_logpdf(lambda: GaussianCopula(sh, bw), X, cfg["cv"]["folds"], cfg["cv"]["repeats"], seed)
        rows.append({"model": "G3_gaussian_copula", "shrink": sh, "bw_factor": bw, "cv_logpdf": s})
    best = max(rows, key=lambda r: r["cv_logpdf"])
    return GaussianCopula(best["shrink"], best["bw_factor"]), rows, best


# ------------------------------------------------------------------ population generator
class PopulationGenerator:
    """Group-conditional generator + (grade, age) sampler. Fitted on FIT-split children only."""

    def __init__(self, models: dict, demo: dict, feature_names: list[str], p_hd: float, age_cfg: tuple[float, tuple]):
        self.models, self.demo, self.names, self.p_hd = models, demo, feature_names, p_hd
        self.age_sd, self.age_bounds = age_cfg

    def sample(self, n: int, rng: np.random.Generator, p_hd: float | None = None):
        import pandas as pd
        p = self.p_hd if p_hd is None else p_hd
        g = (rng.random(n) < p).astype(int)
        out = pd.DataFrame({"group": g})
        X = np.zeros((n, len(self.names)))
        grade = np.zeros(n, int)
        age = np.zeros(n)
        for grp in (0, 1):
            idx = np.where(g == grp)[0]
            if len(idx) == 0:
                continue
            X[idx] = self.models[grp].sample(len(idx), rng)
            gr, ag = self.demo[grp]
            pick = rng.integers(0, len(gr), len(idx))
            grade[idx] = gr[pick]
            age[idx] = np.clip(ag[pick] + rng.normal(0, self.age_sd, len(idx)), *self.age_bounds)
        out["grade"], out["age"] = grade, age
        for j, nme in enumerate(self.names):
            out[nme] = X[:, j]
        return out
