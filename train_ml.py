"""Train the ML move ranker on the PGN corpus and save model/ml_model.pkl.

For every position where a corpus player is to move, the played move is a
positive sample and up to --neg-per-pos other legal moves are negatives
(deterministic stride sample, so training stays balanced and fast even on
a large corpus).

Usage:
    python train_ml.py [--data data/pgn] [--out model/ml_model.pkl]
                       [--model hgb|rf|xgb] [--neg-per-pos 6]
"""

from __future__ import annotations

import argparse
import os
import sys

import chess

from build_model import collect_corpus, iter_pgn_games
from features import FEATURE_NAMES, counters_for, extract_features
from ml_model import MLMoveRanker
from predictor import MovePredictor, player_color_in_game


def build_training_data(games_by_player: dict, predictor: MovePredictor, neg_per_pos: int = 6):
    """Return (X, y) over all corpus positions. Predictor must already be
    trained on the same games (it supplies the book-count features)."""
    X, y = [], []
    for player, games in games_by_player.items():
        model = predictor.players.get(player)
        for game in games:
            color = player_color_in_game(game, player)
            if color is None:
                continue
            board = game.board()
            history: list[str] = []
            node = game
            while node.variations:
                node = node.variations[0]
                move = node.move
                if board.turn == color:
                    exact, opening = counters_for(model, board, history)
                    legal = list(board.legal_moves)
                    # deterministic negative sample: stride through UCI order
                    negatives = [m for m in legal if m.uci() != move.uci()]
                    if len(negatives) > neg_per_pos:
                        step = len(negatives) / neg_per_pos
                        negatives = [negatives[int(i * step)] for i in range(neg_per_pos)]
                    X.append(extract_features(board, move, player, exact, opening))
                    y.append(1)
                    for neg in negatives:
                        X.append(extract_features(board, neg, player, exact, opening))
                        y.append(0)
                history.append(move.uci())
                board.push(move)
    return X, y


def make_estimator(kind: str):
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42)
    if kind == "xgb":
        from xgboost import XGBClassifier  # optional; ImportError is reported by caller
        return XGBClassifier(n_estimators=200, max_depth=4, subsample=0.9, random_state=42)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, random_state=42)


def train_ranker(games_by_player: dict, kind: str = "hgb", neg_per_pos: int = 6) -> tuple[MLMoveRanker, dict]:
    predictor = MovePredictor()
    for player, games in games_by_player.items():
        for game in games:
            predictor.add_game(player, game)
    X, y = build_training_data(games_by_player, predictor, neg_per_pos)
    estimator = make_estimator(kind)
    estimator.fit(X, y)
    info = {"samples": len(X), "positives": sum(y), "features": len(FEATURE_NAMES)}
    return MLMoveRanker(estimator), info


def load_games_by_player(data_dir: str) -> dict:
    corpus = collect_corpus(data_dir)
    return {player: [g for path in files for g in iter_pgn_games(path)] for player, files in corpus.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(__file__)
    ap.add_argument("--data", default=os.path.join(here, "data", "pgn"))
    ap.add_argument("--out", default=os.path.join(here, "model", "ml_model.pkl"))
    ap.add_argument("--model", choices=["hgb", "rf", "xgb"], default="hgb")
    ap.add_argument("--neg-per-pos", type=int, default=6)
    args = ap.parse_args(argv)

    games_by_player = load_games_by_player(args.data)
    total = sum(len(v) for v in games_by_player.values())
    if not total:
        print("No games found - put PGNs in data/pgn/<player>/ first.")
        return 1
    try:
        ranker, info = train_ranker(games_by_player, args.model, args.neg_per_pos)
    except ImportError as exc:
        print(f"Could not train with --model {args.model}: {exc}")
        print("Install the package or use the default --model hgb.")
        return 1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ranker.save(args.out)
    print(f"Trained on {total} games: {info['samples']} samples ({info['positives']} positives), {info['features']} features")
    print(f"ML ranker saved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
