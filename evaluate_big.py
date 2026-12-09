"""Scale-up backtest: player-only vs general-only vs full blend.

Held-out games are the last --test-frac of each Tier A player's corpus
(the same split philosophy as evaluate.py). Three configurations:

* player_only : Tier A position/opening book + tendencies + heuristic
* general_only: Tier B general book (elite games, both colours, first
  25 ply) + Tier B SAN n-gram LM - no personal data at all
* full_blend  : Tier A book with the general book as fallback for
  positions the player never reached, Tier A ML ranker, and a combined
  LM (player LM first, general LM as fallback). This is the Maia
  recipe: pretrain general, specialize personal.

For speed, held-out games are stride-sampled with --game-stride
(default 2 for the biggest corpus) - the split and the stride are
reported with the results so the numbers are reproducible.

Usage: python evaluate_big.py [--test-frac 0.2] [--game-stride 2]
       [--general-games 6000] [--out ../chess_work/out/evaluate_big.json]
"""
from __future__ import annotations
import argparse, gzip, json, math, os, sys, time
from collections import Counter, defaultdict
import chess, chess.pgn
from build_model import iter_pgn_games
from lm_model import NGramLM
from predictor import MovePredictor, PlayerModel, player_color_in_game, position_key
from train_ml import load_games_by_player, train_ranker

HERE = os.path.dirname(__file__)

class LMAdapter:
    """score_moves() adapter: try the wrapped LMs in order."""
    def __init__(self, *lms_with_keys):
        self.parts = lms_with_keys  # list of (lm, key)
    def score_moves(self, board, player, history_san):
        for lm, key in self.parts:
            if lm is None: continue
            s = lm.score_moves(board, key, history_san)
            if s: return s
        return {}

def build_general_model(twic_dir: str, max_games: int, max_ply: int = 25) -> PlayerModel:
    model = PlayerModel("general")
    seen = 0
    for fn in sorted(os.listdir(twic_dir)):
        if seen >= max_games: break
        if not fn.endswith(".pgn"): continue
        for game in iter_pgn_games(os.path.join(twic_dir, fn)):
            if seen >= max_games: break
            board = game.board(); history = []
            node = game; ply = 0
            while node.variations and ply < max_ply:
                node = node.variations[0]; move = node.move
                cname = "white" if board.turn == chess.WHITE else "black"
                model.positions[f"{cname}|{position_key(board)}"][move.uci()] += 1
                model.openings[f"{cname}|{','.join(history)}"][move.uci()] += 1
                piece = board.piece_at(move.from_square)
                if piece is not None: model.piece_freq[chess.piece_name(piece.piece_type)] += 1
                model.total_moves += 1
                history.append(move.uci()); board.push(move); ply += 1
            model.games += 1; seen += 1
    return model

def merge_fallback(player_model: PlayerModel, general: PlayerModel) -> PlayerModel:
    import copy
    m = copy.deepcopy(player_model)
    for k, v in general.positions.items():
        if k not in m.positions: m.positions[k] = Counter(v)
    for k, v in general.openings.items():
        if k not in m.openings: m.openings[k] = Counter(v)
    return m

def phase_of(n): return "opening" if n < 15 else ("middlegame" if n <= 40 else "endgame")

def run(args):
    t0 = time.time()
    all_games = load_games_by_player(os.path.join(HERE, "data", "pgn"))
    games_by_player = {p: g for p, g in all_games.items() if p in ("gukesh", "sindarov")}
    train_games, test_games = {}, {}
    for p, games in games_by_player.items():
        n_test = max(1, math.ceil(len(games) * args.test_frac))
        train_games[p] = games[:-n_test]
        test_games[p] = games[-n_test:][:: args.game_stride]
    print("train", {p: len(g) for p, g in train_games.items()}, "test(sampled)", {p: len(g) for p, g in test_games.items()}, flush=True)

    # Tier A predictor (book) + ML + player LM
    pred_player = MovePredictor()
    for p, games in train_games.items():
        for g in games: pred_player.add_game(p, g)
    ranker, info = train_ranker(train_games, "hgb")
    print("ML ranker (train split):", info, flush=True)
    lm_player = NGramLM(order=4); lm_player.train(train_games)

    # Tier B general model + LM
    general = build_general_model(os.path.join(HERE, "data", "twic_raw"), args.general_games)
    print(f"general book: {general.games} games, {general.total_moves} moves, {len(general.positions)} positions", flush=True)
    with gzip.open(os.path.join(HERE, "model", "lm_general.json.gz"), "rt", encoding="utf-8") as fh:
        gdata = json.load(fh)
    lm_general = NGramLM(gdata.get("order", 4))
    lm_general.models = {"general": {tuple(k.split(" ")) if k else (): Counter(v) for k, v in gdata["models"]["general"].items()}}
    lm_general.unigrams = {"general": Counter(gdata["unigrams"]["general"])}

    # three configurations
    configs = {}
    p_only = MovePredictor(); p_only.players = pred_player.players
    configs["player_only"] = p_only
    g_only = MovePredictor()
    for p in games_by_player: g_only.players[p] = general
    g_only.lm_model = LMAdapter((lm_general, "general"))
    configs["general_only"] = g_only
    full = MovePredictor()
    for p in games_by_player: full.players[p] = merge_fallback(pred_player.players[p], general)
    full.ml_ranker = ranker
    full.lm_model = LMAdapter((lm_player, None), (lm_general, "general"))
    # LMAdapter needs per-player key for player LM: patch by wrapping score to pass player through
    class FullLM:
        def score_moves(self, board, player, hist):
            s = lm_player.score_moves(board, player, hist)
            return s if s else lm_general.score_moves(board, "general", hist)
    full.lm_model = FullLM()
    configs["full_blend"] = full

    tallies = {name: defaultdict(lambda: [0, 0, 0]) for name in configs}
    for player, games in test_games.items():
        for game in games:
            color = player_color_in_game(game, player)
            if color is None: continue
            board = game.board(); hu, hs = [], []
            node = game
            while node.variations:
                node = node.variations[0]; move = node.move
                if board.turn == color:
                    for name, pred in configs.items():
                        preds = pred.predict(board, player, top_n=3, history_uci=hu, history_san=hs, variant="full")
                        ranked = [x["move"] for x in preds]
                        for bucket in ("overall", phase_of(board.fullmove_number)):
                            t = tallies[name][bucket]; t[2] += 1
                            if ranked and ranked[0] == move.uci(): t[0] += 1
                            if move.uci() in ranked[:3]: t[1] += 1
                hu.append(move.uci()); hs.append(board.san(move)); board.push(move)
        print("done player", player, f"{time.time()-t0:.0f}s", flush=True)

    results = {"meta": {"train_games": {p: len(g) for p, g in train_games.items()},
                        "test_games_sampled": {p: len(g) for p, g in test_games.items()},
                        "test_frac": args.test_frac, "game_stride": args.game_stride,
                        "general_games": general.games, "elapsed_s": round(time.time() - t0, 1)}}
    for name, tt in tallies.items():
        results[name] = {b: {"top1": (h1 / n if n else 0), "top3": (h3 / n if n else 0), "n": n} for b, (h1, h3, n) in tt.items()}
        print(f"\n== {name} ==")
        for b in ("overall", "opening", "middlegame", "endgame"):
            if b in results[name] and results[name][b]["n"]:
                r = results[name][b]
                print(f"  {b:<12} top-1 {r['top1']*100:5.1f}%  top-3 {r['top3']*100:5.1f}%  (n={r['n']})")
    if args.out:
        with open(args.out, "w") as fh: json.dump(results, fh, indent=1)
    return results

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--game-stride", type=int, default=2)
    ap.add_argument("--general-games", type=int, default=6000)
    ap.add_argument("--out", default=None)
    return 0 if run(ap.parse_args(argv)) else 1

if __name__ == "__main__":
    sys.exit(main())
