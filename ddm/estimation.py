"""Maximum de vraisemblance du modèle de diffusion sur (temps, bon coup ?)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from .model import DDMParams, censored_likelihood, exact_likelihood

NAMES = ("v", "a", "t0", "sv", "eps")


@dataclass
class DDMFit:
    params: DDMParams
    log_lik: float
    n: int
    stderr: dict
    eps: float
    error_rate: float
    mean_rt: float

    @property
    def aic(self) -> float:
        return 2 * 5 - 2 * self.log_lik


def _pack(p: DDMParams, eps: float) -> np.ndarray:
    return np.array([p.v, np.log(p.a), np.log(p.t0 + 1e-3), np.log(p.sv + 1e-3), np.log(eps / (1 - eps))])


def _unpack(x: np.ndarray) -> DDMParams:
    return DDMParams(v=float(x[0]), a=float(np.exp(x[1])), t0=float(np.exp(x[2]) - 1e-3),
                     sv=float(np.exp(x[3]) - 1e-3))


def _neg_log_lik(x, rt, correct, weight, censored, rt_max, q):
    p = _unpack(x)
    eps = 1 / (1 + np.exp(-x[4]))
    lik = censored_likelihood(rt, correct, p) if censored else exact_likelihood(rt, correct, p)
    # contamination : une part ε des coups ne suit pas le modèle (distraction,
    # pré-coup, coup préparé pendant le temps adverse), répartie uniformément.
    # ε est estimé ; le fixer à 2 % biaisait a et sv sur données simulées.
    cont = np.where(correct, q, 1 - q) / rt_max
    return -np.sum(weight * np.log((1 - eps) * lik + eps * cont + 1e-300))


def fit(rt: np.ndarray, correct: np.ndarray, censored: bool = True) -> DDMFit:
    """Ajuste (v, a, t0, sv, ε) ; w = 0,5 fixé (pas de biais de départ)."""
    rt = np.asarray(rt, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    n = len(rt)
    # temps entiers : on regroupe les couples (temps, issue) identiques
    keys, weight = np.unique(np.c_[rt, correct], axis=0, return_counts=True)
    rt_u, cor_u = keys[:, 0], keys[:, 1].astype(bool)
    q = correct.mean()
    rt_max = rt.max() + 1.0
    args = (rt_u, cor_u, weight, censored, rt_max, q)

    best = None
    m = rt.mean()
    for a0 in (0.5, 1.0, 2.0):
        for sv0 in (0.05, 0.5):
            a_init = a0 * np.sqrt(m)
            x0 = _pack(DDMParams(v=np.log(q / (1 - q)) / a_init, a=a_init, t0=0.2, sv=sv0), 0.01)
            res = optimize.minimize(_neg_log_lik, x0, args=args, method="L-BFGS-B",
                                    bounds=[(-20, 20), (np.log(0.05), np.log(200)),
                                            (np.log(1e-3), np.log(max(rt.min(), 0) + 5)),
                                            (np.log(1e-3), np.log(20)), (-12.0, -1.4)])
            if best is None or res.fun < best.fun:
                best = res
    p = _unpack(best.x)
    return DDMFit(p, -float(best.fun), n, _stderr(best.x, args), float(1 / (1 + np.exp(-best.x[4]))),
                  float(1 - q), float(m))


def _stderr(x: np.ndarray, args) -> dict:
    """Écarts-types par la hessienne numérique, ramenés aux paramètres naturels."""
    h = 1e-4
    k = len(x)
    hess = np.empty((k, k))
    f = lambda y: _neg_log_lik(y, *args)
    for i in range(k):
        for j in range(i, k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            hess[i, j] = hess[j, i] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    try:
        cov = np.linalg.inv(hess)
    except np.linalg.LinAlgError:
        return {name: float("nan") for name in NAMES}
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    # méthode delta : d(e^x)/dx = e^x
    e = 1 / (1 + np.exp(-x[4]))
    jac = np.array([1.0, np.exp(x[1]), np.exp(x[2]), np.exp(x[3]), e * (1 - e)])
    return dict(zip(NAMES, (se * jac).tolist()))
