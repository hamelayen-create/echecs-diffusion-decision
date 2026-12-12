"""Modèle de diffusion (Ratcliff) : densités, simulation, vraisemblance.

Une décision accumule des indices bruités : X(t) = v t + W(t), X(0) = w a.
On répond « bon coup » si X atteint a, « erreur » s'il atteint 0. Le temps
observé ajoute un temps non décisionnel t0 (perception, geste).

- v  : vitesse moyenne d'accumulation (qualité de l'information) ;
- a  : écart entre les bornes (prudence : plus a est grand, plus on est lent et juste) ;
- t0 : temps incompressible ;
- sv : variabilité de v d'un essai à l'autre (ici, d'une position à l'autre).

Le coefficient de diffusion vaut 1 : le temps est en secondes, v en s^-1/2·unité.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DDMParams:
    v: float
    a: float
    t0: float
    sv: float = 0.0
    w: float = 0.5

    def as_tuple(self):
        return self.v, self.a, self.t0, self.sv, self.w


def _log_standard_lower_density(u: np.ndarray, w: float | np.ndarray) -> np.ndarray:
    """Log-densité du premier passage en 0 pour v = 0, a = 1, départ w (Navarro et Fuss, 2009).

    Deux séries équivalentes : celle « temps courts » converge vite pour
    u petit, celle « temps longs » pour u grand. On prend la bonne selon u.
    On factorise le terme dominant de chaque série pour rester stable en
    logarithme quand la densité devient minuscule (u → 0 ou u → ∞).
    """
    u = np.asarray(u, dtype=float)
    w = np.broadcast_to(np.asarray(w, dtype=float), u.shape)
    out = np.full_like(u, -np.inf)
    pos = u > 0
    small = pos & (u < 1.0)
    large = pos & ~small
    if small.any():
        us, ws = u[small], w[small]
        k = np.arange(-7, 8)[:, None]
        x = ws + 2 * k
        s = (x * np.exp(-(x**2 - ws**2) / (2 * us))).sum(0)
        out[small] = -0.5 * np.log(2 * np.pi * us**3) - ws**2 / (2 * us) + np.log(np.maximum(s, 1e-300))
    if large.any():
        ul, wl = u[large], w[large]
        k = np.arange(1, 40)[:, None]
        s = (k * np.exp(-(k**2 - 1) * np.pi**2 * ul / 2) * np.sin(k * np.pi * wl)).sum(0)
        out[large] = np.log(np.pi) - np.pi**2 * ul / 2 + np.log(np.maximum(s, 1e-300))
    return out


def _standard_lower_density(u, w):
    return np.exp(_log_standard_lower_density(u, w))


def first_passage_density(t: np.ndarray, p: DDMParams, upper: np.ndarray | bool) -> np.ndarray:
    """Densité de sortie au temps de décision t (sans t0), par la borne haute ou basse.

    Avec variabilité de dérive sv, v ~ N(v, sv²) est intégré analytiquement.
    La borne haute se ramène à la borne basse par symétrie (v → −v, w → 1 − w).
    """
    t = np.asarray(t, dtype=float)
    upper = np.broadcast_to(np.asarray(upper, dtype=bool), t.shape)
    v = np.where(upper, -p.v, p.v)
    w = np.where(upper, 1 - p.w, p.w)
    a, sv = p.a, p.sv
    out = np.zeros_like(t)
    pos = t > 0
    tt, vv, ww = t[pos], v[pos], w[pos]
    log_f0 = _log_standard_lower_density(tt / a**2, ww) - 2 * np.log(a)
    expo = ((a * ww * sv) ** 2 - 2 * a * vv * ww - vv**2 * tt) / (2 * (1 + sv**2 * tt))
    out[pos] = np.exp(log_f0 + expo - 0.5 * np.log1p(sv**2 * tt))
    return out


def prob_upper(p: DDMParams, n_grid: int = 4001) -> float:
    """Probabilité d'atteindre la borne haute (bon coup)."""
    if p.sv == 0:
        if abs(p.v) < 1e-12:
            return p.w
        return float((1 - np.exp(-2 * p.v * p.a * p.w)) / (1 - np.exp(-2 * p.v * p.a)))
    # moyenne de la formule ci-dessus sur v ~ N(v, sv²)
    z = np.linspace(-8, 8, n_grid)
    vs = p.v + p.sv * z
    vs = np.where(np.abs(vs) < 1e-9, 1e-9, vs)
    pu = -np.expm1(-2 * vs * p.a * p.w) / -np.expm1(-2 * vs * p.a)
    phi = np.exp(-z**2 / 2)
    return float((pu * phi).sum() / phi.sum())


def simulate(p: DDMParams, n: int, rng: np.random.Generator, dt: float = 1e-3,
             t_max: float = 600.0) -> tuple[np.ndarray, np.ndarray]:
    """Simulation d'Euler (pas dt) de n décisions. Renvoie (temps observés, bon coup ?)."""
    v = p.v + p.sv * rng.standard_normal(n)
    x = np.full(n, p.w * p.a)
    t = np.zeros(n)
    done = np.zeros(n, dtype=bool)
    upper = np.zeros(n, dtype=bool)
    sq = np.sqrt(dt)
    step = 0
    while not done.all() and step * dt < t_max:
        idx = np.flatnonzero(~done)
        x[idx] += v[idx] * dt + sq * rng.standard_normal(idx.size)
        t[idx] += dt
        hit_up = x[idx] >= p.a
        hit_lo = x[idx] <= 0
        upper[idx[hit_up]] = True
        done[idx[hit_up | hit_lo]] = True
        step += 1
    return t + p.t0, upper


# ------------------------------------------------------------ vraisemblance
# La pendule Lichess est affichée à la seconde près. Si l'instant réel du
# coup est uniformément réparti dans la seconde, l'écart entre deux lectures
# tronquées vaut le vrai temps ± une erreur de loi triangulaire sur ]−1, 1[.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)
_U = np.r_[(_GL_X - 1) / 2, (_GL_X + 1) / 2]  # nœuds sur [−1, 0] puis [0, 1]
_KERNEL = np.r_[_GL_W / 2, _GL_W / 2] * (1 - np.abs(_U))  # poids × densité triangulaire


def censored_likelihood(rt_obs: np.ndarray, correct: np.ndarray, p: DDMParams,
                        resolution: float = 1.0) -> np.ndarray:
    """Vraisemblance de chaque coup, temps observé à `resolution` seconde près."""
    rt_obs = np.asarray(rt_obs, dtype=float)
    t = rt_obs[:, None] + resolution * _U[None, :] - p.t0
    up = np.broadcast_to(np.asarray(correct, dtype=bool)[:, None], t.shape)
    return first_passage_density(t, p, up) @ _KERNEL


def exact_likelihood(rt: np.ndarray, correct: np.ndarray, p: DDMParams) -> np.ndarray:
    return first_passage_density(np.asarray(rt) - p.t0, p, correct)
