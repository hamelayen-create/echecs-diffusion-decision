"""Construit data/coups_lichess_2026-11.csv.gz à partir de la base ouverte de Lichess.

On télécharge seulement les 60 premiers Mo (sur 31 Go) du fichier de
novembre 2026, ce qui représente environ 190 000 parties, toutes celles
jouées dans les premières heures du 1er novembre. On garde les parties
qui ont à la fois l'évaluation du moteur (%eval) et la pendule (%clk),
soit environ 10 % des parties, puis on écrit une ligne par coup.

    python scripts/extraire_lichess.py

Source : https://database.lichess.org (licence CC0).
"""

from __future__ import annotations

import csv
import gzip
import re
import sys
import urllib.request
from pathlib import Path

URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst"
N_BYTES = 60 * 2**20
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "coups_lichess_2026-11.csv.gz"

HEADER = re.compile(r'\[(\w+) "([^"]*)"\]')
MOVE = re.compile(r"(\d+)(\.|\.\.\.) (\S+) \{ \[%eval ([^\]]+)\] \[%clk (\d+):(\d\d):(\d\d)\] \}")


def download() -> bytes:
    req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{N_BYTES - 1}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def decompress(raw: bytes) -> str:
    """Décompresse un fichier zstd multi-trames, éventuellement tronqué."""
    from compression import zstd  # Python ≥ 3.14

    out, buf = [], raw
    while len(buf) >= 8:
        magic = int.from_bytes(buf[:4], "little")
        if 0x184D2A50 <= magic <= 0x184D2A5F:  # trame « sautable » (index)
            buf = buf[8 + int.from_bytes(buf[4:8], "little"):]
            continue
        d = zstd.ZstdDecompressor()
        try:
            out.append(d.decompress(buf))
        except zstd.ZstdError:
            break
        if not d.eof:  # fin du téléchargement au milieu d'une trame
            break
        buf = d.unused_data
    return b"".join(out).decode("utf-8", "replace")


def parse_eval(s: str) -> float:
    """Évaluation du point de vue des Blancs, en pions ; un mat vaut ±100."""
    if s.startswith("#"):
        return 100.0 if not s.startswith("#-") else -100.0
    return float(s)


def games(text: str):
    for block in text.split("\n\n[Event ")[:-1]:  # la dernière partie peut être coupée
        head, _, moves = block.partition("\n\n")
        tags = dict(HEADER.findall(head))
        if "[%eval" not in moves or "[%clk" not in moves:
            continue
        yield tags, moves


def main() -> None:
    source = sys.argv[1] if len(sys.argv) > 1 else None
    raw = Path(source).read_bytes() if source else download()
    text = decompress(raw)
    OUT.parent.mkdir(exist_ok=True)
    n_games = n_moves = 0
    with gzip.open(OUT, "wt", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["partie", "cadence", "elo", "elo_adverse", "couleur", "demi_coup",
                    "pendule_avant", "pendule_apres", "eval_avant", "eval_apres"])
        for tags, moves in games(text):
            try:
                base, inc = (int(x) for x in tags["TimeControl"].split("+"))
                elo = {"b": int(tags["WhiteElo"]), "n": int(tags["BlackElo"])}
            except (KeyError, ValueError):
                continue
            gid = tags.get("Site", "").rsplit("/", 1)[-1]
            prev_eval = 0.2  # évaluation usuelle de la position initiale
            clock = {"b": float(base), "n": float(base)}
            for ply, m in enumerate(MOVE.finditer(moves), start=1):
                color = "b" if m.group(2) == "." else "n"
                ev = parse_eval(m.group(4))
                clk = int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7))
                w.writerow([gid, f"{base}+{inc}", elo[color], elo["n" if color == "b" else "b"],
                            color, ply, clock[color], clk, prev_eval, ev])
                clock[color] = float(clk)
                prev_eval = ev
                n_moves += 1
            n_games += 1
    print(f"{n_games} parties, {n_moves} coups -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
