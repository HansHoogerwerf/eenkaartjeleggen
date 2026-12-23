"""Duplicate-deal match between two AI players, with error bars.

Every deal is played twice with the teams swapped, so luck of the deal largely
cancels.  Stops at --deals or --seconds, whichever comes first.

    python tools/duel.py opus56 mythos --seconds 300 --workers 7

A name may carry settings for that player: opus56:worlds=0,PRIOR=0.5
(opus56 also takes model=<checkpoint>).
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]


def _player(spec, team, seat, seed):
    from ai_benchmark import _make_player
    name, _, opts = spec.partition(":")
    p = _make_player(name, spec, team, seat, seed)
    for item in filter(None, opts.split(",")):
        key, value = item.split("=")
        if key == "model" and name == "opus56":
            from model_players.opus56_player import get_brain
            p.brain = get_brain(value)
            continue
        if not hasattr(p, key):
            raise ValueError(f"{name} has no setting {key}")
        setattr(p, key, type(getattr(p, key))(float(value)))
    return p


def _deal(job):
    a, b, seed, variant = job
    import main
    main.AI_BID_DELAY = main.AI_PLAY_DELAY = main.TRICK_CLEAR_DELAY = 0.0
    out = []
    for a_team in (0, 1):
        spent, asked = [0.0, 0.0], [0, 0]
        game = main.KlaverjasGame(human_seats={}, log_fn=lambda *x, **k: None,
                                  game_seed=seed, rules_variant=variant)
        game.players = [_player(a if s % 2 == a_team else b, s % 2, s, seed * 43 + s)
                        for s in range(4)]
        for p in game.players:
            p.rules_variant = variant
            who = 0 if p.team == a_team else 1

            def timed(trick, trump, f=p.choose_card, who=who):
                t = time.perf_counter()
                card = f(trick, trump)
                spent[who] += time.perf_counter() - t
                asked[who] += 1
                return card
            p.choose_card = timed
        first = seed % 4
        pts = game._play_round(first, seed, (first + 3) % 4, 1)
        rec = game.replay_data["rounds"][-1]
        out.append((pts[a_team], pts[1 - a_team], rec["declaring_team"] == a_team, rec["nat"],
                    spent[0] / asked[0], spent[1] / asked[1]))
    return out


def main_cli():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--deals", type=int, default=100000)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--variant", default="rotterdam", choices=("rotterdam", "amsterdam"))
    args = ap.parse_args()
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    end = time.time() + args.seconds
    rows, results = [], []

    def jobs():
        # Fixed blocks: every deal that is started is counted, so slow deals
        # are not dropped from the average.
        seed = args.seed * 1_000_003
        while len(rows) < args.deals and time.time() < end:
            block = min(args.workers * 4, args.deals - len(rows))
            yield [(args.a, args.b, seed + i, args.variant) for i in range(block)]
            seed += block
    with Pool(args.workers) as pool:
        for block in jobs():
            rows.extend(pool.map(_deal, block, chunksize=1))
    n = len(rows)
    diff = [sum(r[0] - r[1] for r in pair) / 2 for pair in rows]
    mean = sum(diff) / n
    se = math.sqrt(sum((d - mean) ** 2 for d in diff) / max(1, n - 1) / n)
    flat = [r for pair in rows for r in pair]

    def made(mine):
        d = [r for r in flat if r[2] == mine]
        return f"{len(d) / len(flat):.0%} declared, {sum(not r[3] for r in d) / max(1, len(d)):.1%} made"
    print(f"{args.a} vs {args.b} ({args.variant}): {2 * n} rounds, "
          f"{mean:+.1f} +-{se:.1f} points/round ({16 * mean:+.0f} per 16-round game)\n"
          f"   {args.a}: {made(True)}, {sum(r[4] for r in flat) / len(flat):.2f} s/card\n"
          f"   {args.b}: {made(False)}, {sum(r[5] for r in flat) / len(flat):.2f} s/card")


if __name__ == "__main__":
    main_cli()
