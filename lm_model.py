"""NLP angle: chess games as language - a SAN-token n-gram language model.

A game in SAN ("e4 e5 Nf3 Nc6 Bb5 ...") is a sentence; the next move is
the next token. This module trains, per player, an n-gram model (default
order 4, i.e. the previous 3 SAN tokens as context) with backoff smoothing
over that player's games, counting a token only when it is that player's
own move (the opponent's moves are context, not targets).

At prediction time the distribution over next SAN tokens is constrained
to the legal moves in the current position, which is what makes a plain
language model usable as a move predictor.

The deep-learning counterpart (a small GPT-style transformer over the
same SAN vocabulary) lives in train_transformer.py and is optional.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import chess
import chess.pgn

from predictor import player_color_in_game

SEP = " "


class NGramLM:
    def __init__(self, order: int = 4):
        self.order = order
        # player -> {context_tuple -> Counter(next_san)}
        self.models: dict[str, dict[tuple, Counter]] = {}
        self.unigrams: dict[str, Counter] = {}

    # -- training ---------------------------------------------------------
    def train_game(self, game: chess.pgn.Game, player: str) -> bool:
        color = player_color_in_game(game, player)
        if color is None:
            return False
        board = game.board()
        tokens: list[str] = []
        node = game
        ctx_model = self.models.setdefault(player, defaultdict(Counter))
        unigram = self.unigrams.setdefault(player, Counter())
        while node.variations:
            node = node.variations[0]
            san = board.san(node.move)
            if board.turn == color:
                for n in range(1, self.order):
                    ctx = tuple(tokens[-n:]) if n else ()
                    ctx_model[ctx][san] += 1
                unigram[san] += 1
            tokens.append(san)
            board.push(node.move)
        return True

    def train(self, games_by_player: dict[str, list]) -> dict:
        counts = {}
        for player, games in games_by_player.items():
            n = sum(1 for g in games if self.train_game(g, player))
            counts[player] = n
        return counts

    # -- prediction -------------------------------------------------------
    def score_moves(self, board: chess.Board, player: str, history_san: list[str]) -> dict[str, float]:
        """Return {uci: probability-ish score} over legal moves ({} if no model)."""
        ctx_model = self.models.get(player)
        if not ctx_model:
            return {}
        legal_san = {board.san(m): m.uci() for m in board.legal_moves}
        scores: dict[str, float] = {}
        # Backoff: try longest context first, then shorter, then unigrams.
        counters = []
        for n in range(min(self.order - 1, len(history_san)), 0, -1):
            ctx = tuple(history_san[-n:])
            if ctx in ctx_model:
                counters.append(ctx_model[ctx])
        if self.unigrams.get(player):
            counters.append(self.unigrams[player])
        for counter in counters:
            total = sum(counter.values())
            if not total:
                continue
            weight = 1.0 if not scores else 0.3  # longest context dominates
            for san, count in counter.items():
                if san in legal_san:
                    uci = legal_san[san]
                    scores[uci] = scores.get(uci, 0.0) + weight * count / total
            if scores:
                break
        return scores

    # -- serialization ----------------------------------------------------
    def save(self, path: str) -> None:
        data = {
            "order": self.order,
            "models": {
                player: {SEP.join(ctx): dict(c) for ctx, c in ctxs.items()}
                for player, ctxs in self.models.items()
            },
            "unigrams": {p: dict(c) for p, c in self.unigrams.items()},
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(data, fh)

    @classmethod
    def load(cls, path: str) -> "NGramLM":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        lm = cls(data.get("order", 4))
        lm.models = {
            player: {tuple(k.split(SEP)) if k else (): Counter(v) for k, v in ctxs.items()}
            for player, ctxs in data.get("models", {}).items()
        }
        lm.unigrams = {p: Counter(c) for p, c in data.get("unigrams", {}).items()}
        return lm
