"""Train the SAN n-gram language model and save model/lm.json.

Usage: python train_lm.py [--data data/pgn] [--out model/lm.json] [--order 4]
"""

from __future__ import annotations

import argparse
import os
import sys

from lm_model import NGramLM
from train_ml import load_games_by_player


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(__file__)
    ap.add_argument("--data", default=os.path.join(here, "data", "pgn"))
    ap.add_argument("--out", default=os.path.join(here, "model", "lm.json"))
    ap.add_argument("--order", type=int, default=4)
    args = ap.parse_args(argv)
    games = load_games_by_player(args.data)
    if not sum(len(v) for v in games.values()):
        print("No games found in corpus.")
        return 1
    lm = NGramLM(order=args.order)
    counts = lm.train(games)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    lm.save(args.out)
    print(f"SAN n-gram LM (order {args.order}) trained: {counts}")
    print(f"Saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
