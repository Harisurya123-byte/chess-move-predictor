"""Opening-history reports for the Tier A player corpus.

Reads data/pgn/<player>/*.pgn, parses every game in which the folder
player actually plays (colour detected from the PGN headers), and writes
opening_history_<player>.md with:

* games / score % as White and as Black
* first-move split as White; replies to 1.e4 / 1.d4 / 1.Nf3 / 1.c4 as Black
* top openings by ECO / Opening header (counts + score %)
* most repeated full lines (prefix counters at 10 / 16 / 20 ply)
* year-by-year evolution of the first-move / reply shares
* a "what this predicts" section (for Game 13 it also embeds the model
  line from opening_prediction_game13.md when that file exists)

Usage: python opening_history.py [--data data/pgn] [--players gukesh sindarov]
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter, defaultdict

import chess
import chess.pgn

from build_model import collect_corpus, iter_pgn_games
from predictor import player_color_in_game

HERE = os.path.dirname(__file__)


def result_score(result: str, color) -> float | None:
    if result == "1-0":
        return 1.0 if color == chess.WHITE else 0.0
    if result == "0-1":
        return 0.0 if color == chess.WHITE else 1.0
    if result == "1/2-1/2":
        return 0.5
    return None


def analyse_player(player: str, files: list[str]) -> dict:
    stats = {}
    for color_name, color in (("white", chess.WHITE), ("black", chess.BLACK)):
        games = 0
        points = 0.0
        scored = 0
        first_moves = Counter()          # player's own first move
        replies = defaultdict(Counter)   # black: opponent first move -> reply
        openings = Counter()
        opening_points = defaultdict(float)
        opening_scored = Counter()
        prefixes = {10: Counter(), 16: Counter(), 20: Counter()}
        prefix_points = defaultdict(float)
        by_year_first = defaultdict(Counter)
        years = Counter()
        stats[color_name] = locals().copy()
    # second pass structure: iterate games once, fill the right colour bucket
    buckets = {chess.WHITE: stats["white"], chess.BLACK: stats["black"]}
    total_games = 0
    for path in files:
        for game in iter_pgn_games(path):
            color = player_color_in_game(game, player)
            if color is None:
                continue
            total_games += 1
            bk = buckets[color]
            bk["games"] += 1
            year = (game.headers.get("Date") or "????")[:4]
            bk["years"][year] += 1
            sc = result_score(game.headers.get("Result", "*"), color)
            if sc is not None:
                bk["points"] += sc
                bk["scored"] += 1
            board = game.board()
            sans = []
            node = game
            while node.variations:
                node = node.variations[0]
                sans.append(board.san(node.move))
                board.push(node.move)
            if not sans:
                continue
            if color == chess.WHITE:
                bk["first_moves"][sans[0]] += 1
                bk["by_year_first"][year][sans[0]] += 1
            else:
                bk["replies"][sans[0]][sans[1] if len(sans) > 1 else "-"] += 1
                bk["by_year_first"][year][sans[1] if len(sans) > 1 else "-"] += 1
            eco = game.headers.get("ECO", "?")
            opening = game.headers.get("Opening") or game.headers.get("Variation") or eco
            key = f"{eco} {opening}".strip()
            bk["openings"][key] += 1
            if sc is not None:
                bk["opening_points"][key] += sc
                bk["opening_scored"][key] += 1
            for depth, counter in bk["prefixes"].items():
                if len(sans) >= depth:
                    counter[tuple(sans[:depth])] += 1
    stats["_total"] = total_games
    return stats


def pct(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "-"


def render(player: str, stats: dict) -> str:
    out = [f"# Opening history - {player}", ""]
    out.append(f"Corpus games analysed (player actually on the board): **{stats['_total']}**")
    out.append("")
    for color_name in ("white", "black"):
        bk = stats[color_name]
        games, scored = bk["games"], bk["scored"]
        score = f"{100.0 * bk['points'] / scored:.1f}%" if scored else "-"
        out.append(f"## As {color_name.capitalize()}: {games} games, score {score}")
        out.append("")
        if color_name == "white":
            out.append("### First moves")
            for mv, c in bk["first_moves"].most_common(10):
                out.append(f"- {mv}: {c} ({pct(c, games)})")
        else:
            for opp_first in ("e4", "d4", "Nf3", "c4", "g3"):
                rep = bk["replies"].get(opp_first)
                if not rep:
                    continue
                tot = sum(rep.values())
                tops = ", ".join(f"{m} {pct(c, tot)}" for m, c in rep.most_common(5))
                out.append(f"### Replies to 1.{opp_first} ({tot} games)")
                out.append(f"- {tops}")
        out.append("")
        out.append("### Top openings (ECO / name)")
        for key, c in bk["openings"].most_common(10):
            sc = bk["opening_scored"][key]
            s = f", score {100.0 * bk['opening_points'][key] / sc:.1f}%" if sc else ""
            out.append(f"- {key}: {c} games{s}")
        out.append("")
        for depth in (10, 16, 20):
            tops = bk["prefixes"][depth].most_common(3)
            if not tops:
                continue
            out.append(f"### Most repeated lines to {depth} ply")
            for seq, c in tops:
                pretty = []
                for i in range(0, len(seq), 2):
                    pretty.append(f"{i // 2 + 1}. {seq[i]}" + (f" {seq[i + 1]}" if i + 1 < len(seq) else ""))
                out.append(f"- ({c}x) " + " ".join(pretty))
            out.append("")
        out.append("### Year by year (top choices)")
        for year in sorted(bk["by_year_first"]):
            if year == "????":
                continue
            tot = sum(bk["by_year_first"][year].values())
            tops = ", ".join(f"{m} {pct(c, tot)}" for m, c in bk["by_year_first"][year].most_common(3))
            label = "first move" if color_name == "white" else "reply move"
            out.append(f"- {year} ({tot} games, {label}): {tops}")
        out.append("")
    pred_path = os.path.join(HERE, "opening_prediction_game13.md")
    if os.path.exists(pred_path):
        out.append("## What this predicts for Game 13 (2026-12-10, Sindarov White vs Gukesh Black)")
        out.append("")
        out.append("See `opening_prediction_game13.md` for the model's most probable line "
                   "and the top-3 branching sheet, generated from these repertoires plus "
                   "the general corpus.")
        out.append("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default=os.path.join(HERE, "data", "pgn"))
    ap.add_argument("--players", nargs="+", default=["gukesh", "sindarov"])
    args = ap.parse_args(argv)
    corpus = collect_corpus(args.data)
    for player in args.players:
        files = corpus.get(player) or []
        if not files:
            print(f"{player}: no PGN files found, skipped")
            continue
        stats = analyse_player(player, files)
        md = render(player, stats)
        out_path = os.path.join(HERE, f"opening_history_{player}.md")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"{player}: {stats['_total']} games -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
