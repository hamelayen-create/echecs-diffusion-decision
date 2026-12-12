"""Produit toutes les figures (figures/) et les résultats chiffrés (results.json).
Durée : environ 6 minutes.

    python run_all.py
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ddm.data import ERROR_THRESHOLD, load
from ddm.estimation import fit
from ddm.model import DDMParams, censored_likelihood, first_passage_density, simulate

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})
BLUE, ORANGE, GREEN, RED, GREY = "#2b6cb0", "#dd6b20", "#2f855a", "#c53030", "#718096"

ELO_BANDS = [(0, 1200), (1200, 1500), (1500, 1800), (1800, 2100), (2100, 4000)]
CADENCES = ["60+0", "180+0", "300+0", "600+0"]
CLOCK_BANDS = [(0.5, 1.01), (0.25, 0.5), (0.1, 0.25), (0.0, 0.1)]


def band_label(lo, hi):
    if lo == 0:
        return f"< {hi}"
    if hi >= 4000:
        return f"≥ {lo}"
    return f"{lo}–{hi}"


def describe(f) -> dict:
    p = f.params
    return {"moves": f.n, "error_rate": f.error_rate, "mean_time_s": f.mean_rt,
            "v": p.v, "a": p.a, "t0": p.t0, "sv": p.sv, "eps": f.eps,
            "stderr": f.stderr, "log_lik": f.log_lik}


# ----------------------------------------------------------- 1. illustration
def figure_illustration(p: DDMParams) -> None:
    rng = np.random.default_rng(7)
    fig = plt.figure(figsize=(9.5, 5.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 2.4, 1], hspace=0.05)
    top, mid, bot = (fig.add_subplot(gs[i]) for i in range(3))
    t_end = 30.0
    dt = 0.01
    for i in range(12):
        v = p.v + p.sv * rng.standard_normal()
        x = [p.a * p.w]
        while 0 < x[-1] < p.a and len(x) * dt < t_end:
            x.append(x[-1] + v * dt + np.sqrt(dt) * rng.standard_normal())
        x = np.clip(x, 0, p.a)
        t = p.t0 + np.arange(len(x)) * dt
        color = BLUE if x[-1] >= p.a else (RED if x[-1] <= 0 else GREY)
        mid.plot(t, x, color=color, lw=0.9, alpha=0.85)
    mid.axhline(p.a, color="black", lw=1.5)
    mid.axhline(0, color="black", lw=1.5)
    mid.annotate("", xy=(4, p.a / 2 + 4 * p.v * 1.0 + 0.4), xytext=(0.2, p.a / 2 + 0.4),
                 arrowprops={"arrowstyle": "->", "color": GREEN, "lw": 2})
    mid.text(4.3, p.a / 2 + 4 * p.v + 0.4, "dérive v", color=GREEN, va="center",
             bbox={"facecolor": "white", "alpha": 0.8, "lw": 0})
    mid.text(t_end, p.a + 0.15, "borne « bon coup »", ha="right", va="bottom", color=BLUE)
    mid.text(t_end, -0.15, "borne « erreur »", ha="right", va="top", color=RED)
    mid.annotate("", xy=(-0.6, p.a), xytext=(-0.6, 0), arrowprops={"arrowstyle": "<->"})
    mid.text(-0.9, p.a / 2, "a", ha="right", va="center", fontsize=12)
    mid.set_xlim(-1.5, t_end)
    mid.set_ylim(-1, p.a + 1)
    mid.set_yticks([])
    mid.set_ylabel("Indices accumulés")
    mid.tick_params(labelbottom=False)
    grid = np.linspace(1e-3, t_end, 3000)
    up = first_passage_density(grid - p.t0, p, True)
    lo = first_passage_density(grid - p.t0, p, False)
    top.fill_between(grid, up, color=BLUE, alpha=0.5)
    bot.fill_between(grid, lo, color=RED, alpha=0.5)
    bot.invert_yaxis()
    for ax in (top, bot):
        ax.set_xlim(-1.5, t_end)
        ax.set_yticks([])
        ax.grid(False)
    top.tick_params(labelbottom=False)
    top.set_title("Modèle de diffusion : un coup est joué quand les indices atteignent une borne", fontsize=10)
    bot.set_xlabel("Temps de réflexion (s)")
    top.text(t_end, up.max() * 0.8, f"bons coups ({1 - p_error(p):.0%})", ha="right", color=BLUE, fontsize=8)
    bot.text(t_end, lo.max() * 0.8, f"erreurs ({p_error(p):.0%}), plus lentes", ha="right", color=RED, fontsize=8)
    fig.savefig(FIG / "01_modele.png")
    plt.close(fig)


def p_error(p: DDMParams) -> float:
    grid = np.linspace(1e-4, 400, 200001)
    return float(first_passage_density(grid, p, False).sum() * (grid[1] - grid[0]))


# -------------------------------------------------------------- 2. validation
def validation(n_rep: int = 40, n_moves: int = 20000) -> dict:
    true = DDMParams(v=0.27, a=6.3, t0=0.3, sv=0.2)
    rows = {"censuré": [], "naïf": []}
    for seed in range(n_rep):
        rt, good = simulate(true, n_moves, np.random.default_rng(seed), dt=1e-3)
        # pendule lue à la seconde : l'instant de départ tombe n'importe où dans la seconde
        start = np.random.default_rng(1000 + seed).uniform(0, 1, n_moves)
        obs = np.floor(start + rt) - np.floor(start)
        for name, censored in (("censuré", True), ("naïf", False)):
            f = fit(obs, good, censored=censored)
            rows[name].append([f.params.v, f.params.a, f.params.t0, f.params.sv])
    est = {k: np.array(v) for k, v in rows.items()}
    truth = [true.v, true.a, true.t0, true.sv]
    names = ["v", "a", "t0", "sv"]

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for j, (ax, name) in enumerate(zip(axes, names)):
        lo = min(est["censuré"][:, j].min(), est["naïf"][:, j].min())
        hi = max(est["censuré"][:, j].max(), est["naïf"][:, j].max())
        bins = np.linspace(lo, hi, 18)
        ax.hist(est["naïf"][:, j], bins=bins, color=ORANGE, alpha=0.6, label="arrondi ignoré")
        ax.hist(est["censuré"][:, j], bins=bins, color=BLUE, alpha=0.7, label="arrondi modélisé")
        ax.axvline(truth[j], color=RED, lw=2)
        ax.set_xlabel(name)
    axes[0].set_ylabel("Estimations")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{n_rep} jeux simulés de {n_moves} coups, temps lus à la seconde : "
                 "modéliser l'arrondi supprime le biais sur t0", y=1.04, fontsize=10)
    fig.savefig(FIG / "02_validation.png")
    plt.close(fig)
    return {
        "true": dict(zip(names, truth)),
        **{k: {"mean": dict(zip(names, v.mean(0).tolist())), "sd": dict(zip(names, v.std(0).tolist()))}
           for k, v in est.items()},
    }


# ------------------------------------------------------- 3. ajustement global
def figure_fit(moves, f) -> dict:
    p = f.params
    k = np.arange(0, 61)
    q = 1 - f.error_rate
    rt_max = moves.time_spent.max() + 1
    pred = {}
    for good in (True, False):
        lik = censored_likelihood(k.astype(float), np.full(len(k), good), p)
        cont = (q if good else 1 - q) / rt_max
        pred[good] = len(moves) * ((1 - f.eps) * lik + f.eps * cont)
    obs_good = np.bincount(moves.time_spent[~moves.error].astype(int), minlength=61)[:61]
    obs_err = np.bincount(moves.time_spent[moves.error].astype(int), minlength=61)[:61]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax.bar(k, obs_good, width=0.9, color=BLUE, alpha=0.45, label="bons coups (observés)")
    ax.bar(k, -obs_err, width=0.9, color=RED, alpha=0.45, label="erreurs (observées)")
    ax.plot(k, pred[True], color=BLUE, lw=2, label="modèle")
    ax.plot(k, -pred[False], color=RED, lw=2)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Temps de réflexion lu à la pendule (s)")
    ax.set_ylabel("Nombre de coups (erreurs vers le bas)")
    ax.set_title(f"Parties de 10 minutes : {len(moves):,} coups".replace(",", " "), fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    qs = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    grid = np.linspace(1e-4, 600, 600001)
    out = {}
    for good, color, name in ((True, BLUE, "bons coups"), (False, RED, "erreurs")):
        dens = first_passage_density(grid, p, good)
        cdf = np.cumsum(dens) / dens.sum()
        model_q = grid[np.searchsorted(cdf, qs)] + p.t0
        data_q = np.quantile(moves.time_spent[moves.error != good], qs)
        bx.plot(qs, data_q, "o", color=color, label=f"{name}, données")
        bx.plot(qs, model_q, "-", color=color, label=f"{name}, modèle")
        out[name] = {"quantiles": qs.tolist(), "data": data_q.tolist(), "model": model_q.tolist()}
    bx.set_xlabel("Quantile")
    bx.set_ylabel("Temps (s)")
    bx.set_title("Erreurs plus lentes que les bons coups :\nreproduit ; queue des réflexions longues : sous-estimée",
                 fontsize=9)
    bx.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "03_ajustement.png")
    plt.close(fig)
    return out


# --------------------------------------------------- 4–5. niveau et cadence
def by_condition(moves) -> dict:
    rapid = moves.subset(moves.time_control == "600+0")
    elo = []
    for lo, hi in ELO_BANDS:
        f = fit(*_xy(rapid.subset((rapid.elo >= lo) & (rapid.elo < hi))))
        elo.append({"band": band_label(lo, hi), **describe(f)})
    cad = []
    for tc in CADENCES:
        sub = moves.subset((moves.time_control == tc) & (moves.elo >= 1500) & (moves.elo < 1800))
        cad.append({"cadence": tc, **describe(fit(*_xy(sub)))})
    clock = []
    for lo, hi in CLOCK_BANDS:
        sub = rapid.subset((rapid.clock_fraction >= lo) & (rapid.clock_fraction < hi))
        clock.append({"clock_fraction": [lo, min(hi, 1.0)], **describe(fit(*_xy(sub)))})
    return {"elo_600+0": elo, "cadence_elo_1500_1800": cad, "clock_600+0": clock}


def _xy(m):
    return m.time_spent, ~m.error


def figure_conditions(res: dict) -> None:
    elo, cad = res["elo_600+0"], res["cadence_elo_1500_1800"]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.4))
    xs = np.arange(len(elo))
    labels = [r["band"].replace("–", "–\n") for r in elo]
    for ax, key, title, color in ((axes[0, 0], "error_rate", "Taux d'erreur", GREY),
                                  (axes[0, 1], "v", "Dérive v : qualité de l'information", GREEN),
                                  (axes[0, 2], "a", "Borne a : prudence", BLUE)):
        vals = [r[key] for r in elo]
        err = [1.96 * r["stderr"][key] for r in elo] if key != "error_rate" else None
        ax.errorbar(xs, vals, yerr=err, fmt="o-", color=color, capsize=3)
        ax.set_xticks(xs, labels)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Elo (parties de 10 min)")
    axes[0, 0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0, 2].set_ylim(0, 8)
    xs = np.arange(len(cad))
    labels = [{"60+0": "1 min", "180+0": "3 min", "300+0": "5 min", "600+0": "10 min"}[r["cadence"]] for r in cad]
    for ax, key, title, color in ((axes[1, 0], "mean_time_s", "Temps moyen par coup (s)", GREY),
                                  (axes[1, 1], "error_rate", "Taux d'erreur", GREY),
                                  (axes[1, 2], "a", "Borne a : prudence", BLUE)):
        vals = [r[key] for r in cad]
        err = [1.96 * r["stderr"][key] for r in cad] if key == "a" else None
        ax.errorbar(xs, vals, yerr=err, fmt="o-", color=color, capsize=3)
        ax.set_xticks(xs, labels)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Cadence (joueurs de 1 500 à 1 800)")
    axes[1, 1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[1, 1].set_ylim(0, 0.3)
    axes[1, 2].set_ylim(0, 8)
    fig.suptitle("Le niveau agit sur la dérive, la cadence sur la borne", y=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "04_niveau_et_cadence.png")
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    results = {"error_threshold_win_pct": ERROR_THRESHOLD}
    moves = load()
    results["data"] = {"moves_kept": len(moves),
                       "by_cadence": {tc: int((moves.time_control == tc).sum()) for tc in CADENCES}}
    print("Ajustement global (10 min)…")
    rapid = moves.subset(moves.time_control == "600+0")
    f_all = fit(*_xy(rapid))
    results["global_600+0"] = describe(f_all)
    results["global_600+0"]["quantiles"] = figure_fit(rapid, f_all)
    print("Niveau, cadence, pendule…")
    results["conditions"] = by_condition(moves)
    figure_conditions(results["conditions"])
    ref = results["conditions"]["elo_600+0"][2]
    figure_illustration(DDMParams(ref["v"], ref["a"], max(ref["t0"], 0.3), ref["sv"]))
    print("Validation sur données simulées (≈ 4 min)…")
    results["validation"] = validation()
    (ROOT / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Terminé en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
