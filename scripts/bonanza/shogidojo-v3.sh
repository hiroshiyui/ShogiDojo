#!/bin/sh
# Starts the v3 network as a USI engine. Register this file as an engine in a
# Shogi app such as ShogiHome (将棋ホーム).
# Setup and Floodgate steps: doc/bonanza/Network_and_Search.md, section 6.
#
# For another network, copy this file and change --checkpoint and --name.

# The app may start us in any folder, so go to the repository root first.
cd "$(dirname "$(readlink -f "$0")")/../.." || exit 1

python=virtualenv/bin/python
[ -x "$python" ] || python=python3

# With a clock, the time decides how long v3 thinks: 20000 simulations is more
# than it reaches in a normal game. Without a clock, this is the limit per
# move; lower "Simulations" in the app's engine settings for faster answers.
#
# "$@" passes on extra arguments, e.g.:  shogidojo-v3.sh --device cpu
exec "$python" scripts/bonanza/usi_engine.py \
    --checkpoint checkpoints/bonanza_v3/bonanza_best_weights.pt \
    --name SeiShinShogi-model-v3 --device auto --simulations 20000 "$@"
