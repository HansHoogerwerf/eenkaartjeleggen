"""Train the Opus 5.6 player from nothing but self-play.

One seat-independent network plays all four seats.  Each batch of rounds is
bid and played with a little exploration; TD(lambda) targets come from a value
network that sees all four hands, which takes most of the luck of the deal out
of the targets for the bidding and card-play networks (those only see what the
seat can see).  No other player, heuristic or recorded game is involved.

    python tools/train_opus56.py --minutes 30 --out models/opus56.pt
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_players import opus56_engine as E


def canonical(hands, t, s1, s2):
    """Real-suit hands [B,4,32] -> canonical; s1/s2 = 4 means not offered yet.
    Returns (hands, place of s1, place of s2)."""
    B, dev = hands.shape[0], hands.device
    ar = torch.arange(B, device=dev)
    key = torch.arange(10, 15, device=dev).repeat(B, 1)
    key[ar, s2] = 2
    key[ar, s1] = 1
    key[ar, t] = 0
    key[:, 4] = 99
    order = key.argsort(1)[:, :4]
    place = order.argsort(1)
    place = torch.cat([place, torch.full((B, 1), 4, device=dev)], 1)
    h = hands.view(B, 4, 4, 8).gather(2, order[:, None, :, None].expand(B, 4, 4, 8))
    return h.reshape(B, 4, 32), place[ar, s1], place[ar, s2]


def noisy_argmax(q, legal, temp, eps):
    q = q.float()
    if temp:
        q = q - temp * torch.log(-torch.log(torch.rand_like(q).clamp(1e-9, 1 - 1e-7)))
    if eps:
        q = torch.where(torch.rand(q.shape[0], 1, device=q.device) < eps, torch.rand_like(q), q)
    return q.masked_fill(~legal, -1e9).argmax(1)


def by_team(brains, name, x, team):
    """Evaluate a network, team 0 with brains[0] and team 1 with brains[1]."""
    q = getattr(brains[0], name)(x)
    if brains[1] is not brains[0]:
        q = torch.where((team == 0)[:, None], q, getattr(brains[1], name)(x))
    return q


def deal(B, dev, p_amst):
    owner = torch.rand(B, 32, device=dev).argsort(1).argsort(1) // 8
    hands = owner[:, None] == torch.arange(4, device=dev)[None, :, None]
    s = torch.rand(B, 4, device=dev).argsort(1)
    return (hands, torch.randint(4, (B,), device=dev), s[:, 0], s[:, 1],
            torch.rand(B, device=dev) < p_amst)


@torch.no_grad()
def play_rounds(brains, dealt, temp=0.0, eps=0.0, record=None):
    """record: buffers (features, other hands, cards) of 32 * B rows to fill."""
    hands, first, s1, s2, amst = dealt
    B, dev = hands.shape[0], hands.device
    ar = torch.arange(B, device=dev)
    none = torch.full((B,), 4, device=dev)
    yes = torch.ones(B, 4, dtype=torch.bool, device=dev)
    trump, declarer, kind = none.clone(), none.clone(), none.clone()
    bids = []
    for k, suit in ((E.ROUND1, s1), (E.ROUND2, s2)):
        h, p1, p2 = canonical(hands, suit, s1, s2 if k else none)
        kk = torch.full((B,), k, device=dev)
        for i in range(4):
            seat = (first + i) % 4
            x = E.bid_features(h[ar, seat], kk, torch.full_like(kk, i), p1, p2, amst)
            act = noisy_argmax(by_team(brains, "bid", x, seat & 1), yes[:, :2], temp, eps)
            open_ = trump == 4
            if record is not None:
                bids.append((x, act, seat & 1, open_))
            take = open_ & (act == 1)
            trump = torch.where(take, suit, trump)
            declarer = torch.where(take, seat, declarer)
            kind = torch.where(take, k, kind)
    xs, qs = [], []
    kk = torch.full((B,), E.FORCED, device=dev)
    for t in range(4):
        h, p1, p2 = canonical(hands, torch.full((B,), t, device=dev), s1, s2)
        xs.append(E.bid_features(h[ar, first], kk, torch.zeros_like(kk), p1, p2, amst))
        qs.append(by_team(brains, "bid", xs[-1], first & 1)[:, 1])
    pick = noisy_argmax(torch.stack(qs, 1), yes, temp, eps)
    open_ = trump == 4
    if record is not None:
        bids.append((torch.stack(xs, 1)[ar, pick], torch.ones_like(pick), first & 1, open_))
    trump = torch.where(open_, pick, trump)
    declarer = torch.where(open_, first, declarer)
    kind = torch.where(open_, E.FORCED, kind)

    h, p1, p2 = canonical(hands, trump, s1, torch.where(kind == E.ROUND1, 4, s2))
    st = E.State(h, first, declarer, kind, p1, p2, amst)
    plays, values = [], []
    for n in range(32):
        x, extra, legal = st.features()
        team = st.actor & 1
        card = noisy_argmax(by_team(brains, "play", x, team), legal, temp, eps)
        if record is not None:
            sign = 1.0 - 2.0 * team
            values.append(brains[0].full(torch.cat([x, extra], 1))[:, 0].float() * sign)
            row = slice(n * B, (n + 1) * B)
            for buf, val in zip(record, (x, extra, card)):
                buf[row] = val.to(buf.dtype)
            plays.append(sign)
        st.step(card)
    res = st.result() / E.SCALE
    return (res, bids, plays, values, kind, declarer) if record is not None else res


def duel(a, b, dev, rounds=49152, block=8192):
    """Points per round of a over b on duplicate Rotterdam deals, with standard error."""
    out = []
    with torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda"):
        for _ in range(rounds // block):
            d = deal(block, dev, 0.0)
            out.append((play_rounds((a, b), d) - play_rounds((b, a), d)) * E.SCALE / 2)
    r = torch.cat(out)
    return r.mean().item(), r.std().item() / math.sqrt(len(r))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--out", default="models/opus56.pt")
    ap.add_argument("--batch", type=int, default=8192, help="rounds per iteration")
    ap.add_argument("--minibatch", type=int, default=16384)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--amsterdam", type=float, default=0.35)
    ap.add_argument("--report", type=float, default=2.0, help="minutes between reports")
    ap.add_argument("--init")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep-awake", action="store_true",
                    help="Windows: no sleep while this process runs (changes no settings)")
    a = ap.parse_args()
    if a.keep_awake and sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = lambda: torch.autocast(dev.type, torch.bfloat16, enabled=dev.type == "cuda")
    brain = (E.load_brain(a.init, dev) if a.init else E.Brain(a.width, a.blocks).to(dev)).train()
    ema = copy.deepcopy(brain)
    old = copy.deepcopy(brain)
    opt = torch.optim.AdamW(brain.parameters(), lr=a.lr, weight_decay=1e-4,
                            fused=dev.type == "cuda")
    # One reused buffer keeps the GPU footprint small and constant.
    rows = 32 * a.batch
    X = torch.empty(rows, E.PLAY_DIM, dtype=torch.half, device=dev)
    H = torch.empty(rows, 96, dtype=torch.bool, device=dev)
    A = torch.empty(rows, dtype=torch.long, device=dev)
    t0 = last = time.time()
    it = 0

    def save():
        torch.save({"config": brain.config,
                    "state": {k: v.half().cpu() for k, v in ema.state_dict().items()}}, a.out)

    while True:
        done = (time.time() - t0) / (a.minutes * 60)
        if done >= 1:
            break
        cool = 0.5 * (1 + math.cos(math.pi * done))
        for g in opt.param_groups:
            g["lr"] = a.lr * (0.02 + 0.98 * cool) * min(1, (it + 1) / 200)
        temp, eps, lam = 0.01 + 0.05 * cool, 0.003 + 0.03 * cool, 0.6 + 0.3 * cool
        with amp():
            res, bids, plays, values, kind, declarer = play_rounds(
                (brain, brain), deal(a.batch, dev, a.amsterdam), temp, eps, record=(X, H, A))
        G, targets = res, [None] * 32
        for t in range(31, -1, -1):
            targets[t] = G
            G = (1 - lam) * values[t] + lam * G
        Y = torch.cat([y * sign for y, sign in zip(targets, plays)])
        BX = torch.cat([b[0][b[3]] for b in bids])
        BA = torch.cat([b[1][b[3]] for b in bids])
        BY = torch.cat([(G * (1.0 - 2.0 * b[2]))[b[3]] for b in bids])
        perm = torch.randperm(X.shape[0], device=dev)
        parts = perm.split(a.minibatch)
        bparts = torch.randperm(BX.shape[0], device=dev).chunk(len(parts))
        for idx, bidx in zip(parts, bparts):
            x, y = X[idx].float(), Y[idx]
            with amp():
                q = brain.play(x).gather(1, A[idx, None])[:, 0]
                v = brain.full(torch.cat([x, H[idx].float()], 1))[:, 0]
                b = brain.bid(BX[bidx]).gather(1, BA[bidx, None])[:, 0]
            lq, lv = F.mse_loss(q.float(), y), F.mse_loss(v.float(), y)
            lb = F.mse_loss(b.float(), BY[bidx])
            opt.zero_grad(set_to_none=True)
            (lq + lv + lb).backward()
            torch.nn.utils.clip_grad_norm_(brain.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            decay = min(0.995, 1 - 1 / (it + 2))
            for pe, p in zip(ema.parameters(), brain.parameters()):
                pe.lerp_(p, 1 - decay)
        it += 1
        if it in (1, 5, 20, 50, 100):
            print(f"iteration {it} after {time.time() - t0:.1f} s", flush=True)
        if time.time() - last > a.report * 60:
            last = time.time()
            gain, se = duel(ema, old, dev)
            old = copy.deepcopy(ema)
            sign = 1.0 - 2.0 * (declarer & 1)
            made = (res * sign > 0).float().mean().item()
            mix = [(kind == k).float().mean().item() for k in range(3)]
            print(f"{(last - t0) / 60:5.1f} min  it {it}  rounds {it * a.batch / 1e6:.1f}M  "
                  f"loss q {lq:.4f} full {lv:.4f} bid {lb:.4f}  made {made:.3f}  "
                  f"r1/r2/forced {mix[0]:.2f}/{mix[1]:.2f}/{mix[2]:.2f}  "
                  f"vs previous report {gain:+.2f} +-{se:.2f} pts/round", flush=True)
            save()
    save()
    peak = torch.cuda.max_memory_reserved() / 1e9 if dev.type == "cuda" else 0
    print(f"saved {a.out} after {it} iterations, {it * a.batch / (time.time() - t0):.0f} "
          f"rounds/s, peak GPU memory {peak:.1f} GB")


if __name__ == "__main__":
    main()
