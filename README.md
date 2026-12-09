# Chess Move Predictor - 2026 World Chess Championship

Predict the next move of **Gukesh Dommaraju** (champion) or **Javokhir
Sindarov** (challenger) in the 2026 World Championship (Geneva; games at
15:00 CET) - learned from their own historical games, and run **live**
while a game is being played: every time the position changes, the
predictor prints its top-5 moves *before* the move is played, then scores
itself against the actual move and logs everything to
`predictions_log.csv`.

**The concrete goal: predict through the opening reliably.** Openings are
where a player's preparation and habits dominate, so that is where a
style model has a real edge - see the measured numbers below.

## What it does

1. **Learn** each player's style from a corpus of their PGN games:
   exact positions they have reached, the moves they chose, their
   opening sequences, and which pieces they like to move.
2. **Predict** the next move in any position (FEN, a PGN, or a live
   broadcast) as a ranked top-5 with probabilities and an explanation
   label per move (`played 7x in this exact position`, `opening book`,
   `ML ranker`, `SAN language model`, `engine`, `style+heuristic`).
3. **Go live** on game day against the Lichess broadcast and keep a
   running accuracy score (top-1 / top-3) in `predictions_log.csv`.
4. **Predict the opening**: `predict_opening.py` generates the most
   probable line for a specific game plus a top-3 branching sheet
   (`opening_prediction_game13.md`).

## AI / ML stack - what each technique actually does here

| Technique | File | Role |
|---|---|---|
| Position book (database) | `predictor.py` | Exact-position and opening-sequence indexes built from the player's games. The strongest, most literal signal: "he has been here 7 times and played Nf3 in 5 of them." |
| Gradient-boosting move ranker (ML) | `features.py`, `ml_model.py`, `train_ml.py` | A scikit-learn `HistGradientBoostingClassifier` over one feature vector per legal candidate move (material, checks, castling, centre control, development, book counts, heuristic delta). Learns how *this player* weights those features. Blended at weight 1.2. |
| SAN n-gram language model (NLP) | `lm_model.py`, `train_lm.py` | Chess notation treated as language: an order-4 n-gram model over SAN tokens, per player, with backoff smoothing. At prediction time its next-token distribution is constrained to the legal moves. Blended at weight 1.0. This generalizes across transpositions where the exact-position book is silent - in our real backtest it is the single biggest contributor in the opening. |
| Tiny GPT transformer (deep learning, OPTIONAL) | `train_transformer.py` | A small PyTorch decoder-only transformer over the SAN vocabulary, conditioned on `<player>` + `<colour>` tokens. Verified runnable on the sample corpus on CPU (145k params, loss 4.07 -> 2.26 in 3 epochs, sensible next-move probabilities). Needs `requirements-optional.txt`; nothing else depends on it. |
| Stockfish (engine, OPTIONAL) | `predictor.py` | If a Stockfish binary is provided, its MultiPV top-5 is blended in (weight 2.0). The predictor works fully without it - Stockfish says what is *best*, not what a *human will play*, so it is only one signal. |
| Heuristic evaluator | `predictor.py` | A compact hand-written evaluation (material, checks/captures, simple piece-square tables). It is **not** an engine and is never presented as one. |

**On Maia:** the reference research model for human-move prediction is
Maia (McIlroy-Young et al.), a neural net trained on millions of online
games that matches a specific player's move roughly **half** the time -
the best anyone does, because humans are genuinely unpredictable. This
project does **not** use Maia; it approximates the same idea (learn a
player, predict the human move, not the engine move) with the transparent
blend above, where every prediction can be explained.

Blend weights in `predict()`: exact position 3.0, Stockfish 2.0,
opening book 1.5, ML ranker 1.2, SAN language model 1.0, heuristic 0.7,
piece tendencies 0.3. Probabilities are the blended scores normalized
over all legal moves.

## Honest expectations + measured backtests

Even the best human-move models match a grandmaster's exact move only
about half the time (top-1). Anyone promising much more is selling
something. Here is what THIS code actually measured:

### Real corpus - Gukesh (2,402 games from PGN Mentor)

Backtest: last 20% of his games held out (481 games, 23,905 Gukesh moves
predicted), model trained on the other 1,923 games. Run:
`python evaluate.py --data <gukesh-corpus> --no-ml` (so "full" here =
book + language model + heuristic + tendencies; the ML ranker was not
trained for this run because training it on 109k moves takes ~10+
minutes - run `train_ml.py` overnight settings for the complete stack).

| Variant | Overall top-1 | Overall top-3 | **Opening (1-15) top-1** | **Opening top-3** |
|---|---|---|---|---|
| book only | 4.3% | 14.5% | 1.5% | 11.7% |
| full blend | **20.2%** | **38.0%** | **36.1%** | **56.2%** |

Phase split, full blend: opening top-1 **36.1%** (n=6,733), middlegame
13.9% (n=11,345), endgame 14.2% (n=5,827). The opening is exactly where
the model is strong - more than a third of his opening moves predicted
exactly, and the played move is in the top-3 over half the time. The
book-only variant collapses outside memorized positions (its fallback is
arbitrary), which is precisely why the language model layer exists.

### Bundled sample corpus (20 tiny demo games)

`python evaluate.py` on the sample: full blend opening top-1 6.9%,
top-3 34.5% (n=29). These numbers are **meaningless as skill** - the demo
corpus is 20 short games whose two fake players use almost disjoint
lines, so train and test barely overlap. They exist to prove the pipeline
runs. Real numbers require the real corpus (above).

## Data - getting the real games

```
python download_data.py --championship
```

* **Gukesh: WORKS.** Downloads `Gukesh.zip` from PGN Mentor
  (https://www.pgnmentor.com/players/Gukesh.zip) - 2,402 games,
  extracted to `data/pgn/gukesh/Gukesh.pgn`.
* **Sindarov: PGN Mentor has no Sindarov.zip (404, checked several name
  variants).** Manual step: get his games from TWIC weekly PGNs
  (https://theweekinchess.com/twic) or ChessBase/chessgames, and drop
  `.pgn` files into `data/pgn/sindarov/`. His 2026 match games are also
  arriving round by round via the championship download below.
* **This championship: WORKS.** `--championship` finds the event on the
  Lichess broadcasts API ("FIDE World Chess Championship 2026",
  tournament `qfkdt8mn`) and saves per-round PGNs to
  `data/pgn/championship2026/`, including the **Game 13 round id:
  `S4C6oJ1k`** (Sindarov White, Gukesh Black - confirmed from the round
  PGN headers; Game 1 had Sindarov White and colours alternate).

Then:

```
python build_model.py     # -> model/model.json  (full Gukesh model: 2,402 games, 109,739 moves, 95,429 positions)
python train_ml.py        # -> model/ml_model.pkl   (gradient-boosting ranker)
python train_lm.py        # -> model/lm.json        (SAN n-gram language model)
python evaluate.py        # backtest with variant comparison
```

The committed `model/model.json` / `model/lm.json` are built from the
bundled **sample** corpus only (small enough for git). A full-corpus
model built 2026-12-09 is distributed with the project zip as
`model/model_full.json.gz` (2.5 MB): `gunzip -c model/model_full.json.gz > model/model.json`
to use it directly, or just rerun `build_model.py` (~16 seconds).

### The bundled sample corpus

`data/pgn/sample/demo_a/` and `demo_b/` contain 20 short games built
from famous real opening main lines (Berlin Ruy Lopez, Sicilian Najdorf,
London System, King's Indian, Petrov, Grünfeld, ...) played by two fake
players "Demo A"/"Demo B". They are a **demo corpus so everything runs
out of the box - NOT real Gukesh/Sindarov data.**

## Usage

Setup (Mac):

```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install pytest && python -m pytest -q     # 9 tests
```

Predict from a FEN:

```
python predict.py --player gukesh --color black \
  --fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
python predict.py --player demo_a             # start position, sample model
```

Predict a game's opening (Game 13 defaults: Sindarov White, Gukesh Black):

```
python predict_opening.py                     # -> opening_prediction_game13.md
python predict_opening.py --white gukesh --black sindarov   # e.g. Game 14
```

Optional Stockfish: `brew install stockfish`, then add
`--stockfish $(which stockfish)` to predict/live commands (or set
`STOCKFISH_PATH`).

Optional transformer: `pip install -r requirements-optional.txt`
(CPU wheel), then `python train_transformer.py --epochs 5`.

## LIVE GAME DAY RUNBOOK - Game 13, Wednesday 2026-12-10

Game 13: **Sindarov (White) vs Gukesh (Black)**, 15:00 CET (14:00 UTC),
Lichess broadcast round id **`S4C6oJ1k`** (verified 2026-12-09 from the
Lichess API; the round PGN already exists and shows the correct headers).

**Night before (2026-12-09 evening):**
```
python download_data.py --championship     # refresh match games incl. Game 12
python build_model.py && python train_ml.py && python train_lm.py
python predict_opening.py                  # tonight's opening sheet for Game 13
```

**~14:55 CET on game day:**
```
./start_live.sh --broadcast-round S4C6oJ1k --poll 10
```
(or equivalently `python live_predict.py --broadcast-round S4C6oJ1k` in
the activated venv). This polls
`https://lichess.org/broadcast/round/-/S4C6oJ1k.pgn` every 10 s. Each new
move triggers: score of the previous prediction, board print, and the
top-5 for the player to move. Accuracy accumulates in the terminal and
in `predictions_log.csv`.

**Fallbacks if the broadcast id changes:** find the round at
https://lichess.org/broadcast/fide-world-chess-championship-2026/game-13/S4C6oJ1k
and take the new id from the URL; or use any site exporting PGN with
`--pgn-url <URL>`; or save the game PGN locally as it is published and
use `--pgn-file game13.pgn` (always works).

Game 14 (2026-12-11) flips colours: Gukesh White, Sindarov Black; get
its round id the same way (`download_data.py --championship` prints it,
or the broadcast page). Tiebreaks, if needed: 2026-12-12.

## Files

| File | What |
|---|---|
| `predictor.py` | Core model: position/opening indexes, heuristic, blending, optional Stockfish |
| `features.py` / `ml_model.py` / `train_ml.py` | ML ranker: features, model wrapper, training |
| `lm_model.py` / `train_lm.py` | SAN n-gram language model (NLP) + training |
| `train_transformer.py` | Optional tiny GPT over SAN tokens (PyTorch) |
| `build_model.py` | Build `model/model.json` from `data/pgn/<player>/` |
| `download_data.py` | Best-effort corpus download (PGN Mentor + Lichess championship) |
| `evaluate.py` | Backtest: overall + opening-only + phase splits, per variant |
| `predict.py` | One-off prediction from a FEN |
| `predict_opening.py` | Most-probable opening line + branching sheet for a game |
| `live_predict.py` | Live game-day watcher (PGN file / URL / Lichess broadcast round) |
| `start_live.sh` | Mac launcher for live mode |
| `data/pgn/sample/` | Bundled demo corpus (NOT real player data) |
| `tests/` | pytest suite (9 tests, all passing) |

---

## Scale-up (2026-12-09): the 100,000-game question, answered honestly

Hari's order was "at least 100,000 games of those players - do
everything". Here is the scientific reality, documented rather than
padded: **Gukesh and Sindarov do not have 100,000 recorded games
between them, and never will.** A top grandmaster's entire recorded
career is a few thousand games. What exists, exhaustively collected
from every free public source that would serve the files, is:

* **Tier A - the players: 3,074 unique games** (Gukesh 2,427, Sindarov
  647; per-player, per-colour and per-year detail in
  `opening_history_gukesh.md` / `opening_history_sindarov.md`;
  acquisition detail and failures in `download_log.md`).
* **Tier B - elite background: 541,029 unique games** (TWIC issues
  1600-1674 in bulk), used the way Maia uses its millions: to learn
  how elite humans play in general, before specializing.
* **Total corpus: 544,103 unique games** - the 100k scale, delivered
  where it legitimately exists.

### Model strategy with the big corpus

```
Tier B (541k) -> general SAN language model (first 30 ply, 861,758
                 contexts) + general position/opening book
Tier A (3,074) -> player position book + player LM + player ML ranker
Blend: player book (3.0) > opening book (1.5) > ML ranker (1.2) >
       player LM, general LM as fallback (1.0) > heuristic (0.7);
       general book fills positions the player never reached;
       Stockfish optional (2.0)
```

`evaluate_big.py` re-runs the backtest on held-out Tier A games with
three configurations (train: Gukesh 1,943 + Sindarov 517 games; test:
every 2nd held-out game, Gukesh 243 + Sindarov 65 games):

| Configuration | Overall top-1 | Overall top-3 | **Opening top-1** | **Opening top-3** | n |
|---|---|---|---|---|---|
| player only (Tier A book + tendencies + heuristic) | 24.3% | 38.5% | 35.8% | 51.8% | 15,108 |
| general only (Tier B book + general LM) | 26.3% | 43.5% | **54.1%** | **76.8%** | 15,108 |
| **full blend (what runs live)** | 22.5% | 39.8% | **43.8%** | **62.4%** | 15,108 |

Phase detail, full blend: middlegame top-1 14.1% / top-3 28.3%;
endgame 13.7% / 35.8%. Two honest findings: (1) the general elite
book alone is *stronger in the opening than the personal book* -
elite opening theory is shared, and 6,000 elite games cover more
lines than 2,460 personal ones; personal data wins the endgame
(player-only 20.5% top-1, the best of the three). (2) The current
full blend *dilutes* the book with the ML/LM layers and lands between
its parents in the opening while trailing overall - the blend
weights (see above) are the next tuning target, and the live Game 13
log is exactly the data needed to tune them. Reported, not hidden.

### Game 13 opening prediction (Sindarov White, Gukesh Black)

Most probable line (see `opening_prediction_game13.md` for the full
top-3 branching sheet, now extended to 15 ply):

**1. e4 c5 2. Nf3 Nc6 3. Nc3 e5 4. Bc4 Be7 5. O-O d6 6. a4 Nf6 7. d3 O-O**
(confidence collapses at ply 15 - h3 at 3.9% - which is itself the
honest signal: the model has a real opinion for about seven moves.)

The repertoire data agrees with the direction: Sindarov opens 1.e4 in
70.2% of his White games, and against 1.e4 Gukesh's most-played reply
in this corpus is the Sicilian (1...c5, 267 of 576 visits to the
position in his indexed Black games).

### Social image pack

`~/workspace/linkedin/chess_arc/images_final/` - six images generated
from the real runs (model diagram, backtest chart, predicted opening
sheet, live terminal, code, opening-history chart), sized for
Instagram/WhatsApp/LinkedIn.

> Setup note for the big model: the full Tier A model ships compressed
> as `model/model.json.gz` (the plain JSON is 47 MB). After cloning:
> `gunzip -k model/model.json.gz` (or `gzip -dk ...`), then the
> commands above work as documented. The Tier B raw TWIC files
> (`data/twic_raw/`, 489 MB) are not in the repo - see
> `download_log.md` for the exact URLs to re-fetch them.
