"""Predict the next move for a player from any FEN.

Usage:
    python predict.py --fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1" \
        --player gukesh --color black
    python predict.py --player demo_a            # start position, White to move

Loads model/model.json, and also model/ml_model.pkl / model/lm.json when
they exist (the predictor works without them).
"""

from __future__ import annotations

import argparse
import os
import sys

import chess

from predictor import MovePredictor

HERE = os.path.dirname(__file__)


def load_predictor(model_path: str) -> MovePredictor:
    pred = MovePredictor.load(model_path)
    pred.load_ml(os.path.join(HERE, "model", "ml_model.pkl"))
    pred.load_lm(os.path.join(HERE, "model", "lm.json"))
    return pred


def print_predictions(board: chess.Board, player: str, preds: list[dict]) -> None:
    print(board.unicode(invert_color=True))
    print(f"\n{player} to move ({'White' if board.turn == chess.WHITE else 'Black'}):")
    print(f"{'#':<3}{'Move':<9}{'Prob':<8}Signal / detail")
    for i, p in enumerate(preds, 1):
        detail = f" - {p['detail']}" if p["detail"] else ""
        print(f"{i:<3}{p['san']:<9}{p['probability']*100:>5.1f}%  {p['signal']}{detail}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fen", default=chess.STARTING_FEN)
    ap.add_argument("--player", required=True, help="player key in the model, e.g. gukesh / sindarov / demo_a")
    ap.add_argument("--color", choices=["white", "black"], default=None,
                    help="expected colour of the player (checked against the FEN side to move)")
    ap.add_argument("--model", default=os.path.join(HERE, "model", "model.json"))
    ap.add_argument("--stockfish", default=os.environ.get("STOCKFISH_PATH"))
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args(argv)

    board = chess.Board(args.fen)
    if args.color:
        want = chess.WHITE if args.color == "white" else chess.BLACK
        if board.turn != want:
            print(f"WARNING: FEN says {'White' if board.turn == chess.WHITE else 'Black'} to move, not {args.color}. Predicting for the side to move.")
    pred = load_predictor(args.model)
    if args.player not in pred.players:
        print(f"Player '{args.player}' not in model. Available: {sorted(pred.players)}")
        return 1
    preds = pred.predict(board, args.player, top_n=args.top, stockfish_path=args.stockfish)
    print_predictions(board, args.player, preds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
