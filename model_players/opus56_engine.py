"""Batched Klaverjas simulator, features and networks of the Opus 5.6 player.

Everything is a torch tensor with a leading batch dimension, so the same code
runs self-play training on a GPU (tools/train_opus56.py) and the decision-time
search on a CPU (opus56_player.py).  There is no hand-written strategy here:
only the rules, a description of what a seat can know, and two networks.

Canonical cards: index = suit * 8 + rank with ranks 7 8 9 10 J Q K A and the
trump suit always suit 0.  ``suit_order`` defines the mapping.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PLAIN_POINTS = [0, 0, 0, 10, 2, 3, 4, 11]
TRUMP_POINTS = [0, 0, 14, 10, 20, 3, 4, 11]
PLAIN_STRENGTH = [0, 1, 2, 6, 3, 4, 5, 7]
TRUMP_STRENGTH = [0, 1, 6, 4, 7, 2, 3, 5]

ROUND1, ROUND2, FORCED = 0, 1, 2
SCALE = 100.0  # network values are round points / SCALE


def suit_order(trump: int, first: int | None = None, second: int | None = None) -> list[int]:
    """Real suits in canonical order: trump, then the offered suits, then the rest."""
    order = [trump]
    for s in (first, second, 0, 1, 2, 3):
        if s is not None and s not in order:
            order.append(s)
    return order


class Tables:
    _cache: dict = {}

    def __init__(self, dev):
        def t(x, dtype=torch.long):
            return torch.tensor(x, dtype=dtype, device=dev)
        self.points = t(TRUMP_POINTS + PLAIN_POINTS * 3)
        self.strength = t(TRUMP_STRENGTH + PLAIN_STRENGTH * 3)
        self.suit = t([s for s in range(4) for _ in range(8)])
        self.eye = torch.eye(33, 32, dtype=torch.bool, device=dev)  # row 32 = no card
        self.suit_mask = t([[s == c // 8 for c in range(32)] for s in range(4)], torch.bool)
        # above[h]: trumps stronger than strength h - 1 (h = 0: every trump)
        self.above = t([[c < 8 and TRUMP_STRENGTH[c % 8] > h - 1 for c in range(32)]
                        for h in range(9)], torch.bool)
        self.pos = torch.eye(8, device=dev)

    @classmethod
    def get(cls, dev) -> "Tables":
        key = str(dev)
        if key not in cls._cache:
            cls._cache[key] = cls(dev)
        return cls._cache[key]


def trick_roem(onehot: torch.Tensor) -> torch.Tensor:
    """Roem of a set of at most four cards; onehot is [B, 32] bool."""
    g = onehot.view(-1, 4, 8)
    run3 = g[:, :, :-2] & g[:, :, 1:-1] & g[:, :, 2:]
    any3 = run3.flatten(1).any(1)
    any4 = (run3[:, :, :-1] & run3[:, :, 1:]).flatten(1).any(1)
    same = g.all(1)
    stuk = g[:, 0, 5] & g[:, 0, 6]
    return any3 * 20 + any4 * 30 + stuk * 20 + same.any(1) * 100 + same[:, 4] * 100


class State:
    """A batch of rounds in the card-play phase, all at the same card number."""

    TENSORS = ("hands", "actor", "leader", "declarer", "first", "kind", "s1", "s2", "amst",
               "trick", "trick_no", "played_by", "played_at", "led", "poss", "pts", "roem", "taken")

    def __init__(self, hands, first, declarer, kind, s1, s2, amst):
        """hands [B,4,32] bool (canonical); s1/s2: canonical place of the
        offered suits, 4 when never offered; everything else [B] long/bool."""
        B, dev = hands.shape[0], hands.device
        self.T = Tables.get(dev)
        self.n = 0
        self.hands = hands
        self.actor = first.clone()
        self.leader = first.clone()
        self.first, self.declarer, self.kind = first, declarer, kind
        self.s1, self.s2, self.amst = s1, s2, amst
        self.trick = torch.full((B, 4), 32, device=dev)       # by seat; 32 = none
        self.played_by = torch.zeros(B, 4, 32, dtype=torch.bool, device=dev)
        self.played_at = torch.zeros(B, 32, device=dev)       # (trick + 1) / 8
        self.led = torch.zeros(B, 32, dtype=torch.bool, device=dev)
        self.poss = torch.ones(B, 4, 32, dtype=torch.bool, device=dev)
        self.pts = torch.zeros(B, 2, device=dev)
        self.roem = torch.zeros(B, 2, device=dev)
        self.taken = torch.zeros(B, 2, device=dev)
        self.trick_no = torch.zeros(B, dtype=torch.long, device=dev)

    def select(self, idx) -> "State":
        new = object.__new__(State)
        new.T, new.n = self.T, self.n
        for k in self.TENSORS:
            setattr(new, k, getattr(self, k)[idx])
        return new

    # ── rules ────────────────────────────────────────────────────────────────
    def _table(self):
        """lead suit (4 = none), highest trump strength + 1 (0 = none), winning seat."""
        T, B = self.T, self.actor.shape[0]
        ar = torch.arange(B, device=self.actor.device)
        lead_card = self.trick[ar, self.leader]
        empty = lead_card == 32
        lead = torch.where(empty, 4, T.suit[lead_card.clamp(max=31)])
        c = self.trick.clamp(max=31)
        suit, st = T.suit[c], T.strength[c]
        there = self.trick < 32
        is_tr = there & (suit == 0)
        power = torch.where(is_tr, st + 100,
                            torch.where(there & (suit == lead[:, None]), st, -1))
        high = torch.where(is_tr, st + 1, 0).amax(1)
        return lead, high, power.argmax(1), empty

    def legal(self) -> torch.Tensor:
        T, B = self.T, self.actor.shape[0]
        ar = torch.arange(B, device=self.actor.device)
        hand = self.hands[ar, self.actor]
        lead, high, win, empty = self._table()
        follow = hand & T.suit_mask[lead.clamp(max=3)]
        has_follow = follow.any(1, keepdim=True)
        trumps = hand & T.suit_mask[0]
        over = trumps & T.above[high]
        has_tr, has_over = trumps.any(1, keepdim=True), over.any(1, keepdim=True)
        pw = (((win ^ self.actor) & 1) == 0)[:, None]
        am = self.amst[:, None]
        under = torch.where(am, hand, trumps)
        void = torch.where(~has_tr | (am & pw), hand, torch.where(has_over, over, under))
        follow = torch.where((lead == 0)[:, None] & has_over, over, follow)
        return torch.where(empty[:, None], hand, torch.where(has_follow, follow, void))

    def step(self, card: torch.Tensor) -> None:
        T, B = self.T, self.actor.shape[0]
        ar = torch.arange(B, device=self.actor.device)
        a = self.actor
        lead, high, win, empty = self._table()
        suit, st = T.suit[card], T.strength[card]
        one = T.eye[card]
        # What everybody can conclude from this card about the rest of the hand.
        pw = ((win ^ a) & 1) == 0
        off = ~empty & (suit != lead)
        excused = self.amst & pw
        no_suit = T.suit_mask[lead.clamp(max=3)] & off[:, None]
        failed_over = ~empty & (suit == 0) & (st + 1 < high) & ((lead == 0) | ~excused)
        # A discard means no trump that had to be played.
        discard = off & (suit != 0) & (lead != 0) & ~excused
        no_over = T.above[high] & (failed_over | (discard & self.amst))[:, None]
        no_trump = T.suit_mask[0] & (discard & ~self.amst)[:, None]
        self.poss = self.poss.clone()
        self.poss[ar, a] &= ~(no_suit | no_over | no_trump)
        self.poss &= ~one[:, None]
        self.hands = self.hands.clone()
        self.hands[ar, a] &= ~one
        self.played_by = self.played_by.clone()
        self.played_by[ar, a] |= one
        self.played_at = self.played_at + one * ((self.trick_no + 1) / 8.0)[:, None]
        self.led = self.led | (one & empty[:, None])
        self.trick = self.trick.clone()
        self.trick[ar, a] = card
        self.n += 1
        if self.n % 4:
            self.actor = (a + 1) % 4
            return
        _, _, win, _ = self._table()
        team = win & 1
        last = self.n == 32
        p = T.points[self.trick].sum(1) + (10 if last else 0)
        r = trick_roem(T.eye[self.trick].any(1))
        self.pts, self.roem, self.taken = self.pts.clone(), self.roem.clone(), self.taken.clone()
        self.pts[ar, team] += p
        self.roem[ar, team] += r
        self.taken[ar, team] += 1
        self.trick = torch.full_like(self.trick, 32)
        self.trick_no = self.trick_no + 1
        self.actor = win
        self.leader = win

    def result(self) -> torch.Tensor:
        """Round score of team 0 minus team 1, nat and pit included."""
        tot = self.pts + self.roem + (self.pts == 162) * 100  # pit: all points, as in main.py
        d = self.declarer & 1
        mine = tot.gather(1, d[:, None])[:, 0]
        opp = tot.sum(1) - mine
        diff = torch.where(mine > opp, mine - opp, -(mine + opp))
        return torch.where(d == 0, diff, -diff)

    # ── what the seat to move knows ──────────────────────────────────────────
    def features(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(information-set features, extra features with all hands, legal mask)."""
        T, B = self.T, self.actor.shape[0]
        dev = self.actor.device
        ar = torch.arange(B, device=dev)
        rel = (self.actor[:, None] + torch.arange(4, device=dev)) % 4
        br = ar[:, None]
        hands = self.hands[br, rel]
        hand = hands[:, 0]
        legal = self.legal()
        lead, high, win, empty = self._table()
        poss = self.poss[br, rel[:, 1:]] & ~hand[:, None]
        table = T.eye[self.trick[br, rel[:, 1:]]]
        on_table = table.any(1)
        tp = (on_table * T.points).sum(1) / 50.0
        tr = trick_roem(on_table) / 50.0
        me = (self.actor & 1)[:, None]
        order = torch.cat([me, 1 - me], 1)
        E = T.pos
        scal = torch.cat([
            self.pts.gather(1, order) / 100.0, self.roem.gather(1, order) / 100.0,
            (self.taken.gather(1, order) == 0).float(),
            tp[:, None], tr[:, None], (((win ^ self.actor) & 1) == 0)[:, None] & ~empty[:, None],
            empty[:, None], high[:, None] / 8.0, self.amst[:, None],
        ], 1)
        x = torch.cat([
            hand, legal, self.played_by[br, rel].flatten(1), poss.flatten(1), table.flatten(1),
            self.played_at, self.led, scal,
            E[(self.leader - self.actor) % 4][:, :4], E[(self.declarer - self.actor) % 4][:, :4],
            E[(self.first - self.actor) % 4][:, :4], E[self.kind][:, :3],
            E[self.s1][:, :5], E[self.s2][:, :5], E[self.trick_no],
        ], 1).float()
        return x, hands[:, 1:].flatten(1).float(), legal


PLAY_DIM = 32 * 2 + 128 + 96 + 96 + 64 + 12 + 12 + 3 + 10 + 8
FULL_DIM = PLAY_DIM + 96
BID_DIM = 32 + 3 + 4 + 5 + 5 + 1


def bid_features(hand, kind, pos, s1, s2, amst) -> torch.Tensor:
    """hand [B,32] canonical for the suit on offer; pos = place in the bidding."""
    E = Tables.get(hand.device).pos
    return torch.cat([hand, E[kind][:, :3], E[pos][:, :4], E[s1][:, :5], E[s2][:, :5],
                      amst[:, None]], 1).float()


class Net(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, width: int, blocks: int):
        super().__init__()
        self.inp = nn.Linear(dim_in, width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(blocks))
        self.layers = nn.ModuleList(nn.Linear(width, width) for _ in range(blocks))
        self.out = nn.Linear(width, dim_out)

    def forward(self, x):
        h = F.relu(self.inp(x))
        for n, l in zip(self.norms, self.layers):
            h = h + F.relu(l(n(h)))
        return self.out(h)


class Brain(nn.Module):
    """play: value of each card for the seat to move, from what it can see.
    full: value of a position with all hands open (training and search only).
    bid: value of (pass, declare)."""

    def __init__(self, width: int = 768, blocks: int = 3):
        super().__init__()
        self.config = {"width": width, "blocks": blocks}
        self.play = Net(PLAY_DIM, 32, width, blocks)
        self.full = Net(FULL_DIM, 1, width, blocks)
        self.bid = Net(BID_DIM, 2, 256, 2)


def load_brain(path: str, device="cpu") -> Brain:
    ck = torch.load(path, map_location=device, weights_only=True)
    b = Brain(**ck["config"])
    b.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    return b.to(device).eval()
