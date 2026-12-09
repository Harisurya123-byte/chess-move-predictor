"""Opening prediction sheet for a specific championship game.

Generates the single most probable opening line move-by-move, alternating
each player's OWN model (White's model on White's moves, Black's model on
Black's), greedily taking the blended predictor's top move each ply, plus
a branching sheet: at each of the first ~10 ply, the top-3 candidates.

Stopping rule for the greedy line: stop at move 15 (30 ply), or when the
top-1 probability falls below --min-confidence (default 0.04) - i.e. the
model no longer has a meaningful favourite - whichever comes first.

Game 13 of the 2026 World Championship (2026-12-10): Game 1 had Sindarov
with White and colours alternate every game, so odd games have Sindarov
White. Hence the defaults: --white sindarov --black gukesh.

If the named players are not in the (sample) model yet, the first two
model players are used as stand-ins and the output is labelled as such.

Usage:
    python predict_opening.py [--white sindarov] [--black gukesh]
        [--out opening_prediction_game13.md] [--max-move 15]
"""

from __future__ import annotations

import argparse
import os
import sys

import chess

from predict import load_predictor

HERE = os.path.dirname(__file__)


def generate(white: str, black: str, predictor, max_move: int = 15,
             branch_plies: int = 10, min_confidence: float = 0.04,
             stockfish_path: str | None = None):
    board = chess.Board()
    history_uci: list[str] = []
    history_san: list[str] = []
    line: list[str] = []
    branches: list[dict] = []
    stop_reason = f"reached move {max_move}"
    for ply in range(max_move * 2):
        player = white if board.turn == chess.WHITE else black
        preds = predictor.predict(
            board, player, top_n=3, history_uci=history_uci,
            history_san=history_san, stockfish_path=stockfish_path,
        )
        if not preds:
            stop_reason = "no legal moves"
            break
        if ply < branch_plies:
            branches.append({
                "ply": ply + 1,
                "move_number": board.fullmove_number,
                "player": player,
                "colour": "White" if board.turn == chess.WHITE else "Black",
                "candidates": preds,
                "fen": board.fen(),
            })
        top = preds[0]
        if top["probability"] < min_confidence:
            stop_reason = (
                f"confidence collapsed at ply {ply + 1}: top move {top['san']} "
                f"only {top['probability']*100:.1f}% (< {min_confidence*100:.0f}%)"
            )
            break
        line.append(top["san"])
        history_uci.append(top["move"])
        history_san.append(top["san"])
        board.push(chess.Move.from_uci(top["move"]))
    return line, branches, stop_reason, board


def render_markdown(white, black, line, branches, stop_reason, sample_based: bool) -> str:
    out = []
    out.append("# Opening prediction - 2026 World Championship, Game 13 (2026-12-10)")
    out.append("")
    out.append(f"**White: {white} - Black: {black}**")
    if sample_based:
        out.append("")
        out.append("> SAMPLE-BASED: the real Gukesh/Sindarov corpus is not in the model yet, "
                   "so stand-in demo players were used. Regenerate after running download_data.py + "
                   "build_model.py + train_ml.py + train_lm.py on the real corpus for a real sheet.")
    out.append("")
    out.append("## Most probable line")
    out.append("")
    pretty = []
    for i in range(0, len(line), 2):
        move_no = i // 2 + 1
        pair = f"{move_no}. {line[i]}" + (f" {line[i+1]}" if i + 1 < len(line) else "")
        pretty.append(pair)
    out.append(" ".join(pretty) if pretty else "(no line generated)")
    out.append("")
    out.append(f"Stopping rule triggered: {stop_reason}. "
               f"(Line stops at move 15, or earlier when top-1 probability < 4%.)")
    out.append("")
    out.append("## Branching sheet - top 3 at each of the first plies")
    for b in branches:
        cands = "; ".join(
            f"{c['san']} {c['probability']*100:.1f}% [{c['signal']}]" for c in b["candidates"]
        )
        out.append(f"- Ply {b['ply']} ({b['move_number']}. {b['colour']}, {b['player']}): {cands}")
    out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--white", default="sindarov")
    ap.add_argument("--black", default="gukesh")
    ap.add_argument("--model", default=os.path.join(HERE, "model", "model.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "opening_prediction_game13.md"))
    ap.add_argument("--max-move", type=int, default=15)
    ap.add_argument("--min-confidence", type=float, default=0.04)
    ap.add_argument("--stockfish", default=os.environ.get("STOCKFISH_PATH"))
    args = ap.parse_args(argv)

    predictor = load_predictor(args.model)
    white, black, sample_based = args.white, args.black, False
    available = sorted(predictor.players)
    if white not in predictor.players or black not in predictor.players:
        if len(available) >= 2:
            white, black = available[0], available[1]
            sample_based = True
            print(f"NOTE: '{args.white}'/'{args.black}' not in model; using stand-ins {white}/{black} (sample corpus).")
        else:
            print(f"Model has <2 players: {available}")
            return 1
    line, branches, stop_reason, _board = generate(
        white, black, predictor, max_move=args.max_move,
        min_confidence=args.min_confidence, stockfish_path=args.stockfish,
    )
    md = render_markdown(
        f"{args.white} (stand-in: {white})" if sample_based else white,
        f"{args.black} (stand-in: {black})" if sample_based else black,
        line, branches, stop_reason, sample_based,
    )
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    print(f"\nSaved to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
