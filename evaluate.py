"""Backtest: how well do we predict a player's actual moves?

Holds out the last --test-frac (default 20%) of each player's games,
trains on the rest, then predicts every move of the held-out games.

Reports, per model variant (book-only / book+ML / full blend):
  * overall top-1 and top-3 accuracy
  * OPENING-ONLY (moves 1-15) top-1 / top-3  <- the headline number
  * split by phase: opening (<15) / middlegame (15-40) / endgame (>40)

Usage: python evaluate.py [--data data/pgn] [--test-frac 0.2] [--no-ml]
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict

import chess

from lm_model import NGramLM
from predictor import MovePredictor, player_color_in_game
from train_ml import load_games_by_player, train_ranker


def phase_of(move_number: int) -> str:
    if move_number < 15:
        return "opening"
    if move_number <= 40:
        return "middlegame"
    return "endgame"


def run_backtest(data_dir: str, test_frac: float = 0.2, use_ml: bool = True, use_lm: bool = True) -> dict:
    games_by_player = load_games_by_player(data_dir)
    train_games, test_games = {}, {}
    for player, games in games_by_player.items():
        if len(games) >= 2:
            n_test = max(1, math.ceil(len(games) * test_frac))
            train_games[player] = games[:-n_test]
            test_games[player] = games[-n_test:]
        elif games:
            train_games[player] = games
            test_games[player] = []

    predictor = MovePredictor()
    for player, games in train_games.items():
        for game in games:
            predictor.add_game(player, game)

    if use_ml:
        try:
            ranker, _info = train_ranker(train_games, "hgb")
            predictor.ml_ranker = ranker
        except Exception as exc:
            print(f"(ML ranker unavailable for backtest: {exc})")
    if use_lm:
        lm = NGramLM(order=4)
        lm.train(train_games)
        predictor.lm_model = lm

    variants = ["book", "book_ml", "full"] if use_ml else ["book", "full"]
    # tallies[variant][bucket] = [hits1, hits3, total]
    tallies = {v: defaultdict(lambda: [0, 0, 0]) for v in variants}

    for player, games in test_games.items():
        for game in games:
            color = player_color_in_game(game, player)
            if color is None:
                continue
            board = game.board()
            history_uci: list[str] = []
            history_san: list[str] = []
            node = game
            while node.variations:
                node = node.variations[0]
                move = node.move
                if board.turn == color:
                    for variant in variants:
                        preds = predictor.predict(
                            board, player, top_n=3, history_uci=history_uci,
                            history_san=history_san, variant=variant,
                        )
                        ranked = [p["move"] for p in preds]
                        bucket_phase = phase_of(board.fullmove_number)
                        for bucket in ("overall", bucket_phase):
                            t = tallies[variant][bucket]
                            t[2] += 1
                            if ranked and ranked[0] == move.uci():
                                t[0] += 1
                            if move.uci() in ranked[:3]:
                                t[1] += 1
                history_uci.append(move.uci())
                history_san.append(board.san(move))
                board.push(move)

    results = {}
    for variant in variants:
        results[variant] = {
            bucket: {
                "top1": (h1 / tot if tot else 0.0),
                "top3": (h3 / tot if tot else 0.0),
                "n": tot,
            }
            for bucket, (h1, h3, tot) in tallies[variant].items()
        }
    results["_meta"] = {
        "train_games": sum(len(v) for v in train_games.values()),
        "test_games": sum(len(v) for v in test_games.values()),
    }
    return results


def print_results(results: dict) -> None:
    meta = results.get("_meta", {})
    print(f"Backtest: {meta.get('train_games', '?')} train games, {meta.get('test_games', '?')} held-out games")
    for variant in ("book", "book_ml", "full"):
        if variant not in results:
            continue
        r = results[variant]
        print(f"\n== Variant: {variant} ==")
        for bucket in ("overall", "opening", "middlegame", "endgame"):
            if bucket in r and r[bucket]["n"]:
                b = r[bucket]
                label = "OPENING (moves 1-15)" if bucket == "opening" else bucket
                print(f"  {label:<24} top-1 {b['top1']*100:5.1f}%   top-3 {b['top3']*100:5.1f}%   (n={b['n']})")
    full = results.get("full", {}).get("opening")
    if full:
        print(f"\nHEADLINE - opening-only, full blend: top-1 {full['top1']*100:.1f}%, top-3 {full['top3']*100:.1f}% (n={full['n']})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(__file__)
    ap.add_argument("--data", default=os.path.join(here, "data", "pgn"))
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--no-ml", action="store_true")
    args = ap.parse_args(argv)
    results = run_backtest(args.data, args.test_frac, use_ml=not args.no_ml)
    print_results(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
