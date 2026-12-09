import io
import os

import chess
import chess.pgn
import pytest

from build_model import build
from evaluate import run_backtest
from features import FEATURE_NAMES, extract_features
from live_predict import parse_game
from lm_model import NGramLM
from predict_opening import generate
from predictor import MovePredictor, position_key
from train_ml import load_games_by_player, train_ranker

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data", "pgn")


@pytest.fixture(scope="module")
def predictor():
    pred, _skipped = build(DATA)
    return pred


@pytest.fixture(scope="module")
def games():
    return load_games_by_player(DATA)


def test_position_index_records_moves(predictor):
    model = predictor.players["demo_a"]
    assert model.games >= 5
    assert model.total_moves > 50
    # Start position for White must be indexed with real played moves.
    key = f"white|{position_key(chess.Board())}"
    counter = model.positions[key]
    assert sum(counter.values()) >= 3
    assert all(chess.Move.from_uci(u) in chess.Board().legal_moves for u in counter)


def test_predict_returns_legal_moves_and_probabilities_sum_to_one(predictor):
    board = chess.Board()
    preds = predictor.predict(board, "demo_a", top_n=100)
    legal = {m.uci() for m in board.legal_moves}
    assert preds and all(p["move"] in legal for p in preds)
    assert sum(p["probability"] for p in preds) == pytest.approx(1.0, abs=0.02)
    assert preds == sorted(preds, key=lambda p: p["probability"], reverse=True)


def test_opening_prediction_after_1e4_is_sane(predictor):
    board = chess.Board()
    board.push_san("e4")
    preds = predictor.predict(board, "demo_b", top_n=3, history_uci=["e2e4"], history_san=["e4"])
    top_moves = [p["move"] for p in preds]
    # Demo B's sample replies to 1.e4 include the Sicilian ...c5 and ...e5.
    assert any(m in top_moves for m in ("c7c5", "e7e5"))
    assert preds[0]["signal"] in ("exact position", "opening book", "style+heuristic", "ML ranker", "SAN language model")


def test_feature_extraction_returns_vector(predictor):
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    vec = extract_features(board, move, "demo_a")
    assert len(vec) == len(FEATURE_NAMES)
    assert all(isinstance(v, float) for v in vec)


def test_ml_ranker_trains_on_sample_and_scores_legal_moves(games):
    ranker, info = train_ranker(games, "hgb")
    assert info["samples"] > 100 and info["positives"] > 50
    from predictor import MovePredictor as MP
    pred = MP()
    for player, gs in games.items():
        for g in gs:
            pred.add_game(player, g)
    board = chess.Board()
    scores = ranker.score_moves(board, "demo_a", [], pred.players["demo_a"])
    legal = {m.uci() for m in board.legal_moves}
    assert scores and set(scores) <= legal
    assert all(0.0 <= v <= 1.0 for v in scores.values())


def test_ngram_lm_predicts_legal_move_after_1e4(games):
    lm = NGramLM(order=4)
    counts = lm.train(games)
    assert counts["demo_b"] >= 5
    board = chess.Board()
    board.push_san("e4")
    scores = lm.score_moves(board, "demo_b", ["e4"])
    legal = {m.uci() for m in board.legal_moves}
    assert scores and set(scores) <= legal


def test_backtest_runs_on_sample_corpus():
    results = run_backtest(DATA, test_frac=0.2, use_ml=False, use_lm=True)
    assert results["full"]["opening"]["n"] > 0
    assert 0.0 <= results["full"]["overall"]["top1"] <= 1.0
    assert results["full"]["overall"]["top3"] >= results["full"]["overall"]["top1"]


def test_live_pgn_parsing_detects_new_move():
    pgn1 = '[Event "Live"]\n[White "Gukesh Dommaraju"]\n[Black "Javokhir Sindarov"]\n\n1. e4 e5 2. Nf3 *\n'
    pgn2 = '[Event "Live"]\n[White "Gukesh Dommaraju"]\n[Black "Javokhir Sindarov"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 *\n'
    _g, moves1, _s = parse_game(pgn1)
    _g, moves2, _s = parse_game(pgn2)
    assert len(moves1) == 3
    assert len(moves2) == 5
    assert moves2[:3] == moves1


def test_predict_opening_generates_legal_line(predictor):
    line, branches, _stop, board = generate("demo_a", "demo_b", predictor, max_move=15)
    assert len(line) >= 4
    assert branches and len(branches[0]["candidates"]) == 3
    replay = chess.Board()
    for san in line:
        replay.push_san(san)  # raises if any generated move is illegal
