# Download log - corpus acquisition (2026-12-09)

Every source actually attempted, with the real outcome. Nothing here is
estimated: game counts come from parsing the downloaded files.

## Tier A - player corpus (exhaustive from free sources)

| Source | URL / method | Result |
|---|---|---|
| PGN Mentor, Gukesh | https://www.pgnmentor.com/players/Gukesh.zip (1,745,043 bytes) | OK - 2,402 games in file, 2,397 unique after dedupe |
| PGN Mentor, Sindarov | https://www.pgnmentor.com/players/Sindarov.zip | FAILED - 404; Sindarov has no PGN Mentor player file (checked the full players index at https://www.pgnmentor.com/files.html - no Sindarov entry) |
| TWIC weekly zips, name extraction | 75 issues, twic1600-twic1674, https://theweekinchess.com/zips/twicNNNNg.zip (see Tier B) - every game header-matched for Gukesh/Dommaraju/Sindarov | OK - 954 player-game entries (Gukesh 307, Sindarov 647); after dedupe vs PGN Mentor: +30 new Gukesh games |
| Lichess broadcast, this championship | https://lichess.org/api/broadcast/top -> tournament `qfkdt8mn`, round PGNs https://lichess.org/broadcast/round/-/<id>.pgn | OK - Game 12 PGN (Gukesh-Sindarov, 0-1) and the Game 13 round stub (headers only, no moves yet). Game 13 round id: `S4C6oJ1k` |
| Lichess broadcast search, Sindarov | https://lichess.org/api/broadcast/search?q=Sindarov (39 tours found) + per-round PGNs | PARTIAL / STOPPED - Lichess returned HTTP 429 (rate limit) after 2 tours (Championship: 12 games; Clutch Chess 2026: 18 games extracted in memory, then the run was stopped to respect the rate limit and the in-memory batch was not persisted). Do NOT hammer: Lichess asks for a 60s+ cooldown after a 429. Next step: rerun `fetch_sindarov2.py`-style extraction with >=1.5s pacing between requests and 90s backoff, ideally overnight. The TWIC extraction already covers most of the same 2025-2026 events, so the Tier A Sindarov corpus (647 games) is not missing those events wholesale. |

### Tier A totals (unique, deduplicated by players + date + first 24 moves)

| Player | Games | As White | As Black | Own moves indexed | Positions indexed |
|---|---|---|---|---|---|
| Gukesh | 2,427 | 1,229 | 1,198 | 110,885 | 96,457 |
| Sindarov | 647 | 322 | 325 | 31,131 | 27,629 |
| **Total** | **3,074** | | | 142,016 | |

Reality check: 3,074 is what "all available games of those players"
means in practice. A top grandmaster's entire recorded career is a few
thousand games - Gukesh (playing since 2015, age 20) has ~2.4k in the
free archives, Sindarov (breakthrough 2024-2026) ~0.65k so far. There is
no legitimate source with 100,000 Gukesh+Sindarov games; anyone offering
one is offering other people's games relabelled. The 100k+ scale is
therefore delivered as Tier B background, below.

## Tier B - background corpus (elite/master games)

| Source | URL / method | Result |
|---|---|---|
| TWIC weekly zips in bulk | https://theweekinchess.com/zips/twicNNNNg.zip for NNNN = 1600..1674 (75 issues, 2024-11 to 2026-12), ~152 MB of zips, 489 MB extracted PGN | OK - 547,940 games parsed, **541,029 unique** after dedupe (players + date + first 24 moves) |

* Tier B total corpus (Tier A + Tier B): **544,103 unique games** -
  the >=100,000 target is met more than five times over.
* Tier B usage: SAN n-gram general language model trained on the first
  30 ply of all 541,029 games (861,758 pruned contexts, count >= 2),
  saved as `model/lm_general.json.gz`; general position/opening book
  built from the first 6,000 games (first 25 ply) for the backtest
  blend, `evaluate_big.py`. Indexing Tier B positions beyond the
  opening/early middlegame was deliberately not done: the personal
  layer is where middlegame signal lives, and 541k full-game position
  indexing is not tractable on a laptop-class machine.
* Raw TWIC PGNs are kept locally in `data/twic_raw/` (489 MB, excluded
  from the repo zip - re-downloadable from the URLs above).

## Failures / dead ends (for the record)

* PGN Mentor Sindarov file: does not exist (404 + index check).
* Lichess broadcast bulk extraction: rate-limited (429) - see above.
* KingBase/Lumbra-style mega-bases: not attempted after TWIC alone
  delivered 541k unique games; they are the documented next source if
  a >1M-game background is ever wanted.
