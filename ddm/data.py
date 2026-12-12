"""Chargement des coups Lichess et définition d'une erreur."""

from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data" / "coups_lichess_2026-11.csv.gz"
ERROR_THRESHOLD = 10.0  # points de probabilité de gain perdus (« mistake » chez Lichess)
BOOK_PLIES = 16  # on ignore les 8 premiers coups de chaque camp (théorie d'ouverture)
DECIDED = 5.0  # on ignore les positions déjà jouées d'avance (|éval| ≥ 5 pions)


def win_probability(eval_pawns: np.ndarray) -> np.ndarray:
    """Probabilité de gain (en %) en fonction de l'évaluation, formule de Lichess."""
    cp = np.clip(np.asarray(eval_pawns) * 100, -1000, 1000)
    return 50 + 50 * (2 / (1 + np.exp(-0.00368208 * cp)) - 1)


@dataclass
class Moves:
    time_control: np.ndarray
    elo: np.ndarray
    elo_opponent: np.ndarray
    ply: np.ndarray
    clock_before: np.ndarray  # s, pendule du joueur avant le coup
    time_spent: np.ndarray  # s, lu à la seconde près
    loss: np.ndarray  # points de probabilité de gain perdus par le coup
    base: np.ndarray  # s, temps initial

    @property
    def error(self) -> np.ndarray:
        return self.loss >= ERROR_THRESHOLD

    @property
    def clock_fraction(self) -> np.ndarray:
        return self.clock_before / self.base

    def subset(self, mask: np.ndarray) -> "Moves":
        return Moves(**{k: v[mask] for k, v in self.__dict__.items()})

    def __len__(self) -> int:
        return len(self.elo)


def load(path: Path = DATA) -> Moves:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    tc = np.array([r[1] for r in rows])
    num = np.array([[float(r[i]) for i in (2, 3, 5, 6, 7, 8, 9)] for r in rows])
    elo, elo_opp, ply, clk_before, clk_after, ev_before, ev_after = num.T
    white = np.array([r[4] == "b" for r in rows])
    sign = np.where(white, 1.0, -1.0)  # évaluation du point de vue du joueur au trait
    base, inc = np.array([[float(x) for x in t.split("+")] for t in tc]).T
    loss = win_probability(sign * ev_before) - win_probability(sign * ev_after)
    spent = clk_before - clk_after + inc
    keep = (ply > BOOK_PLIES) & (np.abs(ev_before) < DECIDED) & (spent >= 0)
    m = Moves(tc, elo, elo_opp, ply, clk_before, spent, loss, base)
    return m.subset(keep)
