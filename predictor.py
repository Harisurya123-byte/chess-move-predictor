"""Core move-prediction model for the World Championship predictor.

Pure model logic on top of python-chess: no network, no file watching.

The model learns a player's style from a corpus of their games (PGNs):

* an exact-position index: (colour, position key) -> Counter of moves the
  player actually played in that position, where the position key is the
  piece placement + side to move + castling rights from ``board.fen()``;
* an opening-sequence index: (colour, move-history prefix) -> Counter of
  next moves the player played after that exact sequence;
* general tendencies: how often the player moves each piece type.

Prediction blends those signals with a small, honest heuristic evaluation
of the legal moves (material, checks/captures, and simple piece-square
tables for development / central control). It is NOT an engine. If a
Stockfish binary is supplied, its MultiPV ranking is blended in as one
more signal and the move is labelled ``engine``.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict

import chess
import chess.engine
import chess.pgn

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Compact midgame piece-square tables (from White's perspective, a1 first
# rank order as used by python-chess square indices 0..63). These are the
# well-known simplified tables (Tomasz Michniewski's) - used only to give
# the heuristic a mild preference for development and central control.
PST = {
    chess.PAWN: [
        0, 0, 0, 0, 0, 0, 0, 0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
        5, 5, 10, 25, 25, 10, 5, 5,
        0, 0, 0, 20, 20, 0, 0, 0,
        5, -5, -10, 0, 0, -10, -5, 5,
        5, 10, 10, -20, -20, 10, 10, 5,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    chess.KNIGHT: [
        -50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20, 0, 0, 0, 0, -20, -40,
        -30, 0, 10, 15, 15, 10, 0, -30,
        -30, 5, 15, 20, 20, 15, 5, -30,
        -30, 0, 15, 20, 20, 15, 0, -30,
        -30, 5, 10, 15, 15, 10, 5, -30,
        -40, -20, 0, 5, 5, 0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50,
    ],
    chess.BISHOP: [
        -20, -10, -10, -10, -10, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10,
        -10, 0, 10, 10, 10, 10, 0, -10,
        -10, 10, 10, 10, 10, 10, 10, -10,
        -10, 5, 0, 0, 0, 0, 5, -10,
        -20, -10, -10, -10, -10, -10, -10, -20,
    ],
    chess.ROOK: [
        0, 0, 0, 0, 0, 0, 0, 0,
        5, 10, 10, 10, 10, 10, 10, 5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        0, 0, 0, 5, 5, 0, 0, 0,
    ],
    chess.QUEEN: [
        -20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -5, 0, 5, 5, 5, 5, 0, -5,
        0, 0, 5, 5, 5, 5, 0, -5,
        -10, 5, 5, 5, 5, 5, 0, -10,
        -10, 0, 5, 0, 0, 0, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20,
    ],
    chess.KING: [
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -20, -30, -30, -40, -40, -30, -30, -20,
        -10, -20, -20, -20, -20, -20, -20, -10,
        20, 20, 0, 0, 0, 0, 20, 20,
        20, 30, 10, 0, 0, 10, 30, 20,
    ],
}


def position_key(board: chess.Board) -> str:
    """Normalized position key: piece placement + side to move + castling."""
    parts = board.fen(en_passant="fen").split()
    return " ".join(parts[:3])


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def player_color_in_game(game: chess.pgn.Game, player: str):
    """Return chess.WHITE/BLACK if `player` plays that colour in `game`.

    Matching is forgiving: the normalized player token (e.g. 'gukesh' or
    'demoa') just has to appear inside the normalized header name.
    Returns None if the player does not appear in the headers.
    """
    token = _norm_name(player)
    if not token:
        return None
    if token in _norm_name(game.headers.get("White", "")):
        return chess.WHITE
    if token in _norm_name(game.headers.get("Black", "")):
        return chess.BLACK
    return None


def _pst_value(piece_type: int, square: int, color: chess.Color) -> int:
    table = PST[piece_type]
    if color == chess.WHITE:
        return table[chess.square_mirror(square)]
    return table[square]


def heuristic_score(board: chess.Board, move: chess.Move) -> float:
    """Small honest heuristic for one legal move, in centipawn-ish units.

    Rewards: captured material (MVV), promotions, giving check, moving a
    piece to a better square (piece-square tables), castling. Penalizes
    moving into an immediate recapture only via the simple SEE-lite below
    (captured value minus cheapest attacker value) - kept deliberately
    simple and documented as such.
    """
    piece = board.piece_at(move.from_square)
    if piece is None:
        return 0.0
    score = 0.0
    captured = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        score += PIECE_VALUES[chess.PAWN]
    elif captured is not None:
        score += PIECE_VALUES[captured.piece_type]
        # SEE-lite: if the destination is defended, discount by our piece.
        if board.is_attacked_by(not piece.color, move.to_square):
            score -= 0.6 * PIECE_VALUES[piece.piece_type]
    if move.promotion:
        score += PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN]
    # Piece-square delta (development / central control).
    score += 0.35 * (
        _pst_value(piece.piece_type, move.to_square, piece.color)
        - _pst_value(piece.piece_type, move.from_square, piece.color)
    )
    if board.is_castling(move):
        score += 30.0
    board.push(move)
    if board.is_check():
        score += 25.0
    board.pop()
    return score


class PlayerModel:
    """Style model for one player, JSON-serializable."""

    def __init__(self, name: str):
        self.name = name
        self.games = 0
        # "white|<poskey>" -> Counter(uci)
        self.positions: dict[str, Counter] = defaultdict(Counter)
        # "white|<uci,uci,...>" prefix -> Counter(uci)
        self.openings: dict[str, Counter] = defaultdict(Counter)
        self.piece_freq: Counter = Counter()
        self.total_moves = 0

    # -- learning ---------------------------------------------------------
    def add_game(self, game: chess.pgn.Game) -> bool:
        """Index one game. Returns False if the player is not in it."""
        color = player_color_in_game(game, self.name)
        if color is None:
            return False
        self.games += 1
        board = game.board()
        history: list[str] = []
        colour_name = "white" if color == chess.WHITE else "black"
        node = game
        while node.variations:
            node = node.variations[0]
            move = node.move
            if board.turn == color:
                pkey = f"{colour_name}|{position_key(board)}"
                self.positions[pkey][move.uci()] += 1
                okey = f"{colour_name}|{','.join(history)}"
                self.openings[okey][move.uci()] += 1
                piece = board.piece_at(move.from_square)
                if piece is not None:
                    self.piece_freq[chess.piece_name(piece.piece_type)] += 1
                self.total_moves += 1
            history.append(move.uci())
            board.push(move)
        return True

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "games": self.games,
            "total_moves": self.total_moves,
            "positions": {k: dict(v) for k, v in self.positions.items()},
            "openings": {k: dict(v) for k, v in self.openings.items()},
            "piece_freq": dict(self.piece_freq),
        }

    @classmethod
    def from_dict(cls, name: str, data: dict) -> "PlayerModel":
        m = cls(name)
        m.games = data.get("games", 0)
        m.total_moves = data.get("total_moves", 0)
        m.positions = defaultdict(Counter, {k: Counter(v) for k, v in data.get("positions", {}).items()})
        m.openings = defaultdict(Counter, {k: Counter(v) for k, v in data.get("openings", {}).items()})
        m.piece_freq = Counter(data.get("piece_freq", {}))
        return m


class MovePredictor:
    """A set of PlayerModels plus the blending prediction logic."""

    def __init__(self, players: dict[str, PlayerModel] | None = None):
        self.players: dict[str, PlayerModel] = players or {}
        # Optional learned layers, attached by load_ml() / load_lm().
        # predict() works fully without either of them.
        self.ml_ranker = None
        self.lm_model = None

    def load_ml(self, path: str) -> bool:
        """Attach the scikit-learn move ranker if the file exists."""
        import os
        if not os.path.exists(path):
            return False
        from ml_model import MLMoveRanker
        self.ml_ranker = MLMoveRanker.load(path)
        return True

    def load_lm(self, path: str) -> bool:
        """Attach the SAN n-gram language model if the file exists."""
        import os
        if not os.path.exists(path):
            return False
        from lm_model import NGramLM
        self.lm_model = NGramLM.load(path)
        return True

    # -- learning ---------------------------------------------------------
    def add_game(self, player: str, game: chess.pgn.Game) -> bool:
        model = self.players.setdefault(player, PlayerModel(player))
        return model.add_game(game)

    # -- serialization ----------------------------------------------------
    def to_dict(self) -> dict:
        return {"players": {name: m.to_dict() for name, m in self.players.items()}}

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh)

    @classmethod
    def load(cls, path: str) -> "MovePredictor":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        players = {name: PlayerModel.from_dict(name, d) for name, d in data.get("players", {}).items()}
        return cls(players)

    def stats(self) -> dict:
        return {
            name: {
                "games": m.games,
                "moves": m.total_moves,
                "positions_indexed": len(m.positions),
                "opening_prefixes": len(m.openings),
            }
            for name, m in self.players.items()
        }

    # -- prediction -------------------------------------------------------
    def predict(
        self,
        board: chess.Board,
        player: str,
        top_n: int = 5,
        history_uci: list[str] | None = None,
        history_san: list[str] | None = None,
        stockfish_path: str | None = None,
        stockfish_time: float = 0.3,
        variant: str = "full",
    ) -> list[dict]:
        """Ranked predictions for `player` to move in `board`.

        Returns a list of dicts: move (UCI), san, probability (sums to
        ~1.0 over ALL legal moves; the list is the top `top_n`),
        signal (label), detail (human-readable counts).
        """
        legal = list(board.legal_moves)
        if not legal:
            return []
        model = self.players.get(player)
        colour_name = "white" if board.turn == chess.WHITE else "black"

        raw: dict[str, float] = {m.uci(): 0.02 for m in legal}
        signals: dict[str, str] = {m.uci(): "style+heuristic" for m in legal}
        details: dict[str, str] = {m.uci(): "" for m in legal}
        strength: dict[str, int] = {m.uci(): 0 for m in legal}  # signal priority

        # Blend weights (documented in README):
        #   exact position 3.0, opening book 1.5, ML ranker 1.2,
        #   SAN language model 1.0, Stockfish 2.0 (rank-based),
        #   heuristic 0.7, piece tendencies 0.3. Probabilities are the
        #   blended scores normalized over all legal moves.
        # Variants for backtesting: "book" = exact+opening only,
        # "book_ml" = book + ML ranker, "full" = everything available.
        if variant == "full":
            # Heuristic, min-max normalized to 0..1.
            heur = {m.uci(): heuristic_score(board, m) for m in legal}
            lo, hi = min(heur.values()), max(heur.values())
            span = (hi - lo) or 1.0
            for uci, val in heur.items():
                raw[uci] += 0.7 * (val - lo) / span

        if model is not None and variant == "full":
            # (c) general tendencies: how often this player moves each piece.
            if model.total_moves:
                for move in legal:
                    piece = board.piece_at(move.from_square)
                    if piece is not None:
                        freq = model.piece_freq.get(chess.piece_name(piece.piece_type), 0) / model.total_moves
                        raw[move.uci()] += 0.3 * freq * len(chess.PIECE_TYPES)

            # (b) opening-sequence history.
            if history_uci is not None:
                okey = f"{colour_name}|{','.join(history_uci)}"
                counter = model.openings.get(okey)
                if counter:
                    total = sum(counter.values())
                    for uci, count in counter.items():
                        if uci in raw:
                            raw[uci] += 1.5 * count / total
                            if strength[uci] < 2:
                                signals[uci] = "opening book"
                                details[uci] = f"played {count}x after this opening sequence ({total} games reached it)"
                                strength[uci] = 2

            # (a) exact position history - strongest signal.
            pkey = f"{colour_name}|{position_key(board)}"
            counter = model.positions.get(pkey)
            if counter:
                total = sum(counter.values())
                for uci, count in counter.items():
                    if uci in raw:
                        raw[uci] += 3.0 * count / total
                        signals[uci] = "exact position"
                        details[uci] = f"played {count}x in this exact position ({total} visits)"
                        strength[uci] = 3

        # (d) ML ranker (scikit-learn) blend, when a trained model exists.
        if variant in ("full", "book_ml") and self.ml_ranker is not None:
            try:
                ml_scores = self.ml_ranker.score_moves(board, player, history_uci or [], model)
                if ml_scores:
                    mx = max(ml_scores.values()) or 1.0
                    for uci, p in ml_scores.items():
                        if uci in raw:
                            raw[uci] += 1.2 * p / mx
                            if strength[uci] < 1:
                                signals[uci] = "ML ranker"
                                details[uci] = f"ML P(played)={p:.3f}"
                                strength[uci] = 1
            except Exception:
                pass

        # (e) SAN n-gram language model blend, when trained.
        if variant == "full" and self.lm_model is not None and history_san is not None:
            try:
                lm_scores = self.lm_model.score_moves(board, player, history_san)
                if lm_scores:
                    mx = max(lm_scores.values()) or 1.0
                    for uci, p in lm_scores.items():
                        if uci in raw:
                            raw[uci] += 1.0 * p / mx
                            if strength[uci] < 1:
                                signals[uci] = "SAN language model"
                                details[uci] = f"n-gram LM score={p:.3f}"
                                strength[uci] = 1
            except Exception:
                pass

        # (f) optional Stockfish MultiPV blend.
        if stockfish_path and variant == "full":
            try:
                engine_scores = self._stockfish_scores(board, stockfish_path, stockfish_time)
                for rank, (uci, _cp) in enumerate(engine_scores):
                    if uci in raw:
                        raw[uci] += 2.0 * (1.0 / (rank + 1))
                        if strength[uci] < 1:
                            signals[uci] = "engine"
                            details[uci] = f"Stockfish MultiPV rank {rank + 1}"
                            strength[uci] = 1
                        elif "Stockfish" not in details[uci]:
                            details[uci] = (details[uci] + f"; Stockfish rank {rank + 1}").strip("; ")
            except Exception:
                pass  # engine is optional; never let it break prediction

        total_raw = sum(raw.values()) or 1.0
        results = []
        for move in legal:
            uci = move.uci()
            results.append(
                {
                    "move": uci,
                    "san": board.san(move),
                    "probability": raw[uci] / total_raw,
                    "signal": signals[uci],
                    "detail": details[uci],
                }
            )
        results.sort(key=lambda r: r["probability"], reverse=True)
        return results[:top_n]

    @staticmethod
    def _stockfish_scores(board: chess.Board, path: str, time_limit: float):
        engine = chess.engine.SimpleEngine.popen_uci(path)
        try:
            infos = engine.analyse(board, chess.engine.Limit(time=time_limit), multipv=5)
            out = []
            for info in infos:
                pv = info.get("pv")
                score = info["score"].pov(board.turn)
                cp = score.score(mate_score=100000) or 0
                if pv:
                    out.append((pv[0].uci(), cp))
            return out
        finally:
            engine.quit()
