"""Feature extraction for the ML move ranker.

For every position, each legal candidate move becomes one feature vector.
The features are deliberately chess-obvious (material, checks, castling,
centre control, development, book counts) - the ML model's job is to learn
how a particular player weights them, not to discover chess from scratch.
"""

from __future__ import annotations

import chess

from predictor import PIECE_VALUES, heuristic_score, position_key

FEATURE_NAMES = [
    "player_id",
    "colour",               # 1 = White, 0 = Black
    "move_number",
    "phase",                # 0 opening (<15), 1 middlegame (15-40), 2 endgame (>40)
    "piece_moved",          # 1 pawn .. 6 king
    "is_capture",
    "captured_value",       # normalized by queen value
    "gives_check",
    "is_castling",
    "is_pawn_move",
    "is_centre_pawn_move",  # pawn lands on d4/e4/d5/e5 (or pushes to centre file/rank zone)
    "target_centrality",    # 0..1, 1 = one of the four centre squares
    "develops_minor",       # knight/bishop leaving its home square
    "moves_developed_piece",  # piece no longer on its starting square
    "exact_position_count",   # times THIS move was played in this exact position
    "exact_position_visits",  # times this position was reached at all
    "opening_prefix_count",   # times THIS move followed this exact move sequence
    "heuristic_delta",        # heuristic_score() / 500
]

PLAYER_IDS = {"gukesh": 1, "sindarov": 2, "demo_a": 3, "demo_b": 4}
CENTRE_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}
HOME_SQUARES = {
    chess.B1, chess.G1, chess.C1, chess.F1,
    chess.B8, chess.G8, chess.C8, chess.F8,
}


def _centrality(square: int) -> float:
    f, r = chess.square_file(square), chess.square_rank(square)
    dist = max(abs(f - 3.5), abs(r - 3.5))  # 0.5 at centre .. 3.5 at corners
    return 1.0 - (dist - 0.5) / 3.0


def extract_features(
    board: chess.Board,
    move: chess.Move,
    player: str,
    exact_counter=None,
    opening_counter=None,
) -> list[float]:
    """Feature vector for one candidate `move` in `board` for `player`.

    `exact_counter` / `opening_counter` are the player's Counters for this
    position / opening prefix (or None), used for the book-count features.
    """
    piece = board.piece_at(move.from_square)
    piece_type = piece.piece_type if piece else 0
    captured = board.piece_at(move.to_square)
    captured_value = 0
    if board.is_en_passant(move):
        captured_value = PIECE_VALUES[chess.PAWN]
    elif captured is not None:
        captured_value = PIECE_VALUES[captured.piece_type]

    board.push(move)
    gives_check = board.is_check()
    board.pop()

    move_number = board.fullmove_number
    phase = 0 if move_number < 15 else (1 if move_number <= 40 else 2)
    exact_count = exact_counter.get(move.uci(), 0) if exact_counter else 0
    exact_visits = sum(exact_counter.values()) if exact_counter else 0
    prefix_count = opening_counter.get(move.uci(), 0) if opening_counter else 0

    return [
        float(PLAYER_IDS.get(player.lower(), 5 + (abs(hash(player.lower())) % 50))),
        1.0 if board.turn == chess.WHITE else 0.0,
        float(move_number),
        float(phase),
        float(piece_type),
        1.0 if (captured is not None or board.is_en_passant(move)) else 0.0,
        captured_value / 900.0,
        1.0 if gives_check else 0.0,
        1.0 if board.is_castling(move) else 0.0,
        1.0 if piece_type == chess.PAWN else 0.0,
        1.0 if (piece_type == chess.PAWN and move.to_square in CENTRE_SQUARES) else 0.0,
        _centrality(move.to_square),
        1.0 if (piece_type in (chess.KNIGHT, chess.BISHOP) and move.from_square in HOME_SQUARES) else 0.0,
        1.0 if move.from_square not in HOME_SQUARES and piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) else 0.0,
        float(exact_count),
        float(exact_visits),
        float(prefix_count),
        heuristic_score(board, move) / 500.0,
    ]


def counters_for(model, board: chess.Board, history_uci: list[str]):
    """Look up (exact_counter, opening_counter) for a position from a PlayerModel."""
    if model is None:
        return None, None
    colour = "white" if board.turn == chess.WHITE else "black"
    exact = model.positions.get(f"{colour}|{position_key(board)}")
    opening = model.openings.get(f"{colour}|{','.join(history_uci)}")
    return exact, opening
