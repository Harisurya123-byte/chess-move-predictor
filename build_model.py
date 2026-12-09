"""Build model/model.json from the PGN corpus in data/pgn/.

Layout expected:

    data/pgn/<player>/*.pgn      e.g. data/pgn/gukesh/, data/pgn/sindarov/
    data/pgn/sample/<demo>/*.pgn bundled demo corpus

Player identity comes from the folder name; the player's colour in each
game is detected from the PGN White/Black headers (see
predictor.player_color_in_game). PGN files placed directly in data/pgn/
are attributed to a player only if exactly one known player folder name
appears in the headers - otherwise they are skipped and reported.

Usage:
    python build_model.py [--data data/pgn] [--out model/model.json]
"""

from __future__ import annotations

import argparse
import io
import os
import sys

import chess.pgn

from predictor import MovePredictor


def iter_pgn_games(path: str):
    with open(path, encoding="utf-8", errors="replace") as fh:
        while True:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            yield game


def collect_corpus(data_dir: str):
    """Return {player: [pgn_file, ...]} from the folder layout."""
    corpus: dict[str, list[str]] = {}
    if not os.path.isdir(data_dir):
        return corpus
    for entry in sorted(os.listdir(data_dir)):
        full = os.path.join(data_dir, entry)
        if os.path.isdir(full):
            if entry == "sample":
                for sub in sorted(os.listdir(full)):
                    subfull = os.path.join(full, sub)
                    if os.path.isdir(subfull):
                        corpus[sub] = [
                            os.path.join(subfull, f)
                            for f in sorted(os.listdir(subfull))
                            if f.lower().endswith(".pgn")
                        ]
            else:
                corpus[entry] = [
                    os.path.join(full, f)
                    for f in sorted(os.listdir(full))
                    if f.lower().endswith(".pgn")
                ]
    return corpus


def build(data_dir: str) -> tuple[MovePredictor, dict]:
    predictor = MovePredictor()
    corpus = collect_corpus(data_dir)
    skipped: dict[str, int] = {}
    for player, files in corpus.items():
        skipped[player] = 0
        for path in files:
            for game in iter_pgn_games(path):
                if not predictor.add_game(player, game):
                    skipped[player] += 1
    return predictor, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(__file__), "data", "pgn"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "model", "model.json"))
    args = ap.parse_args(argv)

    predictor, skipped = build(args.data)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    predictor.save(args.out)

    print(f"Model written to {args.out}")
    stats = predictor.stats()
    if not stats:
        print("WARNING: no games indexed. Put PGNs in data/pgn/<player>/ first.")
    for player, s in sorted(stats.items()):
        print(
            f"  {player}: {s['games']} games, {s['moves']} moves indexed, "
            f"{s['positions_indexed']} positions, {s['opening_prefixes']} opening prefixes"
            + (f" ({skipped.get(player, 0)} games skipped: player not in headers)" if skipped.get(player) else "")
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
