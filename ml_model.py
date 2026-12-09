"""ML move ranker: a scikit-learn classifier over candidate-move features.

One training sample per (position, legal move): label 1 for the move the
player actually played, 0 for the others. At prediction time the
classifier's P(played) for every legal move is the ML score that
predictor.predict() blends in (weight documented in predictor.py).

Default estimator: HistGradientBoostingClassifier (fast, no extra deps
beyond scikit-learn). RandomForest is available via --model rf in
train_ml.py. XGBoost is used only if it happens to be installed and
--model xgb is requested - it is never a hard dependency.
"""

from __future__ import annotations

import pickle

import chess

from features import FEATURE_NAMES, counters_for, extract_features


class MLMoveRanker:
    def __init__(self, estimator=None, feature_names=None):
        self.estimator = estimator
        self.feature_names = feature_names or FEATURE_NAMES

    def score_moves(self, board: chess.Board, player: str, history_uci, player_model) -> dict[str, float]:
        """Return {uci: P(played)} for every legal move ({} if untrained)."""
        if self.estimator is None:
            return {}
        exact, opening = counters_for(player_model, board, history_uci or [])
        rows, ucis = [], []
        for move in board.legal_moves:
            rows.append(extract_features(board, move, player, exact, opening))
            ucis.append(move.uci())
        if not rows:
            return {}
        proba = self.estimator.predict_proba(rows)
        classes = list(self.estimator.classes_)
        pos_idx = classes.index(1) if 1 in classes else -1
        return {uci: float(proba[i][pos_idx]) for i, uci in enumerate(ucis)}

    def save(self, path: str) -> None:
        with open(path, "wb") as fh:
            pickle.dump({"estimator": self.estimator, "feature_names": self.feature_names}, fh)

    @classmethod
    def load(cls, path: str) -> "MLMoveRanker":
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        return cls(data["estimator"], data.get("feature_names"))
