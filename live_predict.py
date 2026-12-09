"""LIVE mode for game day: watch the championship game and predict each move.

Every time the position changes and it is a player's turn, this prints the
board and the top-5 predicted moves BEFORE the move is played. When the
actual move arrives it is scored against the prediction that was on the
table for that position (hit top-1 / top-3 / miss), appended to
predictions_log.csv, and the running live accuracy is printed.

Sources (exactly one required):
  --pgn-file PATH          watch a local PGN file (simplest, always works)
  --pgn-url URL            poll any URL that serves the game PGN
  --broadcast-round ID     Lichess broadcast round: polls
                           https://lichess.org/broadcast/round/-/{id}.pgn
                           (constant LICHESS_BROADCAST_ROUND_URL below -
                           change it there if Lichess changes the format;
                           the streaming variant is
                           https://lichess.org/api/stream/broadcast/round/{id}.pgn)

Other flags: --model, --poll (seconds, default 10), --once (print one
prediction for the current position and exit), --log (CSV path),
--stockfish PATH (or STOCKFISH_PATH env var).

Player mapping is automatic from the PGN White/Black headers: a header
containing 'Gukesh' maps to model player 'gukesh', 'Sindarov' to
'sindarov', anything else to the model player whose name appears in the
header, falling back to the first model players.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import os
import sys
import time

import chess
import chess.pgn
import requests

from predictor import MovePredictor
from predict import load_predictor

LICHESS_BROADCAST_ROUND_URL = "https://lichess.org/broadcast/round/-/{id}.pgn"
LICHESS_BROADCAST_STREAM_URL = "https://lichess.org/api/stream/broadcast/round/{id}.pgn"
HERE = os.path.dirname(__file__)


def parse_game(pgn_text: str):
    """Parse the first game in a PGN text. Returns (game, moves_uci, sans)."""
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return None, [], []
    board = game.board()
    moves, sans = [], []
    for move in game.mainline_moves():
        sans.append(board.san(move))
        moves.append(move.uci())
        board.push(move)
    return game, moves, sans


def map_players(game, predictor: MovePredictor) -> tuple[str, str]:
    def match(header_name: str, fallback_idx: int) -> str:
        low = (header_name or "").lower()
        for key in predictor.players:
            if key.replace("_", " ") in low or key in low:
                return key
        if "gukesh" in low:
            return "gukesh"
        if "sindarov" in low:
            return "sindarov"
        keys = sorted(predictor.players)
        return keys[fallback_idx] if len(keys) > fallback_idx else "unknown"
    return match(game.headers.get("White", ""), 0), match(game.headers.get("Black", ""), -1 if len(predictor.players) > 1 else 0)


class LivePredictor:
    def __init__(self, predictor: MovePredictor, log_path: str, stockfish_path=None):
        self.predictor = predictor
        self.log_path = log_path
        self.stockfish_path = stockfish_path
        self.processed_plies = 0
        self.pending = None  # prediction made for the current position
        self.hits1 = self.hits3 = self.total = 0
        self._log_header_needed = not os.path.exists(log_path)

    def _log(self, row: dict) -> None:
        with open(self.log_path, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                "ply", "move_number", "player", "predicted_top1", "predicted_top3",
                "actual", "result", "fen",
            ])
            if self._log_header_needed:
                writer.writeheader()
                self._log_header_needed = False
            writer.writerow(row)

    def process(self, pgn_text: str) -> bool:
        """Handle one snapshot of the game PGN. Returns True if it changed."""
        game, moves, sans = parse_game(pgn_text)
        if game is None:
            return False
        if len(moves) < self.processed_plies:
            self.processed_plies = 0  # game reset / new game
            self.pending = None
        if len(moves) == self.processed_plies and self.pending is not None:
            return False
        white, black = map_players(game, self.predictor)

        # Score every newly arrived move against the prediction that was
        # pending for its position (recomputed deterministically if needed).
        board = game.board()
        history_uci: list[str] = []
        history_san: list[str] = []
        for ply in range(len(moves)):
            if ply >= self.processed_plies:
                player = white if board.turn == chess.WHITE else black
                preds = self.predictor.predict(
                    board, player, top_n=5, history_uci=history_uci,
                    history_san=history_san, stockfish_path=self.stockfish_path,
                )
                ranked = [p["move"] for p in preds]
                actual = moves[ply]
                self.total += 1
                if ranked and ranked[0] == actual:
                    result, self.hits1, self.hits3 = "hit top-1", self.hits1 + 1, self.hits3 + 1
                elif actual in ranked[:3]:
                    result, self.hits3 = "hit top-3", self.hits3 + 1
                else:
                    result = "miss"
                self._log({
                    "ply": ply + 1, "move_number": board.fullmove_number, "player": player,
                    "predicted_top1": preds[0]["san"] if preds else "",
                    "predicted_top3": " ".join(p["san"] for p in preds[:3]),
                    "actual": sans[ply], "result": result, "fen": board.fen(),
                })
                print(f"  Move played: {sans[ply]} -> {result} "
                      f"(live accuracy: top-1 {self.hits1}/{self.total}, top-3 {self.hits3}/{self.total})")
            history_uci.append(moves[ply])
            history_san.append(sans[ply])
            board.push(chess.Move.from_uci(moves[ply]))
        self.processed_plies = len(moves)

        # Predict the next move for the side to move.
        player = white if board.turn == chess.WHITE else black
        preds = self.predictor.predict(
            board, player, top_n=5, history_uci=history_uci,
            history_san=history_san, stockfish_path=self.stockfish_path,
        )
        self.pending = preds
        print("\n" + board.unicode(invert_color=True))
        print(f"Move {board.fullmove_number} - {player} ({'White' if board.turn == chess.WHITE else 'Black'}) to move. Top predictions:")
        for i, p in enumerate(preds, 1):
            detail = f" - {p['detail']}" if p["detail"] else ""
            print(f"  {i}. {p['san']:<8} {p['probability']*100:5.1f}%  [{p['signal']}]{detail}")
        return True


def fetch_text(args) -> str:
    if args.pgn_file:
        with open(args.pgn_file, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    if args.broadcast_round:
        url = LICHESS_BROADCAST_ROUND_URL.format(id=args.broadcast_round)
    else:
        url = args.pgn_url
    resp = requests.get(url, timeout=20, headers={"User-Agent": "chess-move-predictor/1.0"})
    resp.raise_for_status()
    return resp.text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pgn-file", default=None)
    ap.add_argument("--pgn-url", default=None)
    ap.add_argument("--broadcast-round", default=None, metavar="ID")
    ap.add_argument("--model", default=os.path.join(HERE, "model", "model.json"))
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--log", default=os.path.join(HERE, "predictions_log.csv"))
    ap.add_argument("--stockfish", default=os.environ.get("STOCKFISH_PATH"))
    args = ap.parse_args(argv)

    if not (args.pgn_file or args.pgn_url or args.broadcast_round):
        print("Give exactly one source: --pgn-file, --pgn-url or --broadcast-round")
        return 2

    predictor = load_predictor(args.model)
    live = LivePredictor(predictor, args.log, args.stockfish)

    if args.once:
        live.process(fetch_text(args))
        return 0

    print(f"Watching game (poll every {args.poll}s). Ctrl-C to stop.")
    last_hash = None
    try:
        while True:
            try:
                text = fetch_text(args)
                h = hashlib.sha256(text.encode()).hexdigest()
                if h != last_hash:
                    last_hash = h
                    live.process(text)
            except Exception as exc:
                print(f"(fetch error, will retry: {exc})")
            time.sleep(args.poll)
    except KeyboardInterrupt:
        print(f"\nStopped. Live accuracy: top-1 {live.hits1}/{live.total}, top-3 {live.hits3}/{live.total}. Log: {args.log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
