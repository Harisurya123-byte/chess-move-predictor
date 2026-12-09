#!/bin/bash
# Game-day launcher (Mac). Usage:
#   ./start_live.sh --broadcast-round <ROUND_ID>
#   ./start_live.sh --pgn-url <URL>
#   ./start_live.sh --pgn-file <PATH>
# Any extra args are passed straight to live_predict.py.
set -e
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  python3.12 -m venv .venv || python3 -m venv .venv
  .venv/bin/pip install -r requirements.txt
fi
exec .venv/bin/python live_predict.py "$@"
