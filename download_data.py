"""Best-effort download of the real Gukesh / Sindarov PGN corpus.

What it tries, in order:
  1. PGN Mentor player files (https://www.pgnmentor.com/players/):
       https://www.pgnmentor.com/players/Gukesh.zip
       https://www.pgnmentor.com/players/Sindarov.zip
     Downloaded zips are extracted into data/pgn/gukesh/ and
     data/pgn/sindarov/.
  2. With --championship: find this World Championship on the Lichess
     broadcasts API (https://lichess.org/api/broadcast/top), then try the
     tournament PGN endpoints for the already-played games and save them
     to data/pgn/championship2026/.

NOTHING here fabricates data. Every failure is printed with the manual
alternative: download TWIC (theweekinchess.com) weekly PGN archives or a
championship games PGN by hand and drop the .pgn files into
data/pgn/gukesh/ and data/pgn/sindarov/, then rerun build_model.py.

Usage: python download_data.py [--championship]
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile

import requests

HERE = os.path.dirname(__file__)
PGNMENTOR = {
    "gukesh": "https://www.pgnmentor.com/players/Gukesh.zip",
    "sindarov": "https://www.pgnmentor.com/players/Sindarov.zip",
}
HEADERS = {"User-Agent": "chess-move-predictor/1.0 (personal research)"}
MANUAL = (
    "Manual alternative: download the player's games from PGN Mentor "
    "(https://www.pgnmentor.com/players/) or TWIC weekly PGNs "
    "(https://theweekinchess.com/twic) and unzip the .pgn files into "
    "data/pgn/<player>/, then run: python build_model.py"
)


def try_pgnmentor(player: str, url: str, dest_dir: str) -> bool:
    print(f"[{player}] trying {url}")
    try:
        resp = requests.get(url, timeout=60, headers=HEADERS)
        resp.raise_for_status()
        zf = zipfile.ZipFile(io.BytesIO(resp.content))
        os.makedirs(dest_dir, exist_ok=True)
        pgns = [n for n in zf.namelist() if n.lower().endswith(".pgn")]
        if not pgns:
            print(f"[{player}] zip downloaded but contains no .pgn files: {zf.namelist()}")
            return False
        for name in pgns:
            target = os.path.join(dest_dir, os.path.basename(name))
            with open(target, "wb") as fh:
                fh.write(zf.read(name))
            print(f"[{player}] extracted {target} ({os.path.getsize(target)} bytes)")
        return True
    except Exception as exc:
        print(f"[{player}] FAILED: {exc}")
        print(f"[{player}] {MANUAL}")
        return False


def try_championship(dest_dir: str) -> bool:
    print("[championship] querying https://lichess.org/api/broadcast/top")
    try:
        resp = requests.get("https://lichess.org/api/broadcast/top", timeout=30, headers=HEADERS)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        print(f"[championship] FAILED to list broadcasts: {exc}")
        print("[championship] Manual alternative: open the event on "
              "https://lichess.org/broadcast, download the games PGN, and save it into data/pgn/championship2026/")
        return False

    candidates = []
    for section in ("active", "upcoming"):
        entries = data.get(section) or []
        if not isinstance(entries, list):
            continue
        for b in entries:
            if not isinstance(b, dict):
                continue
            tour = b.get("tour", {})
            name = (tour.get("name") or "").lower()
            if "world chess championship" in name or "gukesh" in name or "sindarov" in name:
                candidates.append(b)
    if not candidates:
        print("[championship] No World Championship broadcast found in the Lichess top list right now.")
        print("[championship] Manual alternative: find the event at https://lichess.org/broadcast "
              "and use live_predict.py --broadcast-round <round-id> on game day.")
        return False

    ok = False
    os.makedirs(dest_dir, exist_ok=True)
    for b in candidates:
        tour = b.get("tour", {})
        print(f"[championship] found '{tour.get('name')}' (tournament id {tour.get('id')})")
        # The per-round PGN endpoint is the reliable one:
        #   https://lichess.org/broadcast/round/-/<roundId>.pgn
        rounds = [b.get("round"), b.get("roundToLink")]
        for rnd in rounds:
            if not isinstance(rnd, dict) or not rnd.get("id"):
                continue
            rid, rname = rnd["id"], rnd.get("name", "round")
            url = f"https://lichess.org/broadcast/round/-/{rid}.pgn"
            print(f"[championship] round '{rname}' id={rid} startsAt={rnd.get('startsAt')}")
            print(f"[championship]   live command on game day: python live_predict.py --broadcast-round {rid}")
            try:
                r = requests.get(url, timeout=60, headers=HEADERS)
                r.raise_for_status()
                if "[Event" not in r.text:
                    print(f"[championship]   {url} returned no PGN yet (game not started?)")
                    continue
                target = os.path.join(dest_dir, f"{rname.replace(' ', '').lower()}_{rid}.pgn")
                with open(target, "w", encoding="utf-8") as fh:
                    fh.write(r.text)
                print(f"[championship]   saved {target} ({len(r.text)} bytes)")
                ok = True
            except Exception as exc:
                print(f"[championship]   {url} failed: {exc}")
    if not ok:
        print("[championship] Broadcast found but no round PGN available yet.")
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--championship", action="store_true")
    args = ap.parse_args(argv)
    results = {}
    for player, url in PGNMENTOR.items():
        results[player] = try_pgnmentor(player, url, os.path.join(HERE, "data", "pgn", player))
    if args.championship:
        results["championship"] = try_championship(os.path.join(HERE, "data", "pgn", "championship2026"))
    print("\nSummary:", {k: ("OK" if v else "FAILED - see manual step above") for k, v in results.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
