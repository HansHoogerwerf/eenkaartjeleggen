"""Opus 5.6: a self-taught Klaverjas player.

The networks (opus56_engine.py) learned bidding and card play from self-play
only (tools/train_opus56.py).  At the table each card is chosen in four steps:

1. Propose deals that agree with everything the played cards prove.
2. Weigh each deal by how well it explains what the other seats did: would
   they have bid, passed and played like that with those cards?
3. Play every legal card out in the likeliest deals, all four seats using the
   card network on what they would know themselves.
4. Average those results with the network's own estimate.

Bids come straight from the bidding network.

Environment: OPUS56_WORLDS (deals per decision, default 96; 0 = no search),
OPUS56_BID_MARGIN (points a declaration must be worth over a pass),
OPUS56_MODEL_PATH, and AI_CARD_BUDGET (seconds per card, default 1).
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import torch

import main
from klaverjas.constants import RANKS, SUITS
from model_players import opus56_engine as E

DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models" / "opus56.pt"
_brains: dict[str, E.Brain] = {}
_brain_lock = threading.Lock()


def get_brain(path: str) -> E.Brain:
    with _brain_lock:
        if path not in _brains:
            _brains[path] = E.load_brain(path)
        return _brains[path]


class Opus56Player(main.Player):
    PROPOSALS = 768        # deals drawn from the rules alone
    CANDIDATES = 192       # deals judged on the cards played so far
    CHUNK = 32             # deals played out between looks at the clock
    BID_TEMP = 0.10        # how sharply the others follow the networks
    PLAY_TEMP = 0.06
    SLIP = 0.10            # chance that a seat did something else entirely
    PRIOR = 0.35           # weight of the network's own estimate

    def __init__(self, name, team, seat_idx=0, rng_seed=None, model_path=None, worlds=None):
        super().__init__(name, team, seat_idx)
        self.np_rng = np.random.default_rng(rng_seed)
        self.brain = get_brain(str(
            model_path or os.environ.get("OPUS56_MODEL_PATH") or DEFAULT_MODEL))
        self.worlds = int(os.environ.get("OPUS56_WORLDS", "96")) if worlds is None else worlds
        self.bid_margin = float(os.environ.get("OPUS56_BID_MARGIN", "0")) / E.SCALE
        self.budget = float(os.environ.get("AI_CARD_BUDGET", "1.0"))
        self.start_round()

    # ── what happens at the table ────────────────────────────────────────────
    def start_round(self) -> None:
        super().start_round()
        self.bids: list[tuple[int, int, bool, bool]] = []
        self.plays: list[tuple[int, int]] = []
        self.public: E.State | None = None

    def receive_hand(self, cards) -> None:
        super().receive_hand(cards)
        self.dealt = [(SUITS.index(c.suit), RANKS.index(c.rank)) for c in cards]

    def observe_bid(self, player_idx, suit, declared, forced) -> None:
        self.bids.append((player_idx, SUITS.index(suit), declared, forced))

    def observe_trick_play(self, player_idx, card, lead_suit) -> None:
        self._begin_play()
        c = self._id(card)
        self.plays.append((player_idx, c))
        self.public.step(torch.tensor([c]))

    # ── bidding ──────────────────────────────────────────────────────────────
    def _offered(self) -> tuple[int | None, int | None]:
        s1 = self.bids[0][1] if self.bids else None
        s2 = self.bids[4][1] if len(self.bids) > 4 and not self.bids[4][3] else None
        return s1, s2

    @staticmethod
    def _bid_input(hands, order, kind, pos, s1, s2, amst):
        """hands [K,32] canonical for `order`."""
        K = hands.shape[0]
        full = lambda v: torch.full((K,), v)
        place = lambda s: 4 if s is None else order.index(s)
        return E.bid_features(hands, full(kind), full(pos), full(place(s1)), full(place(s2)),
                              full(amst))

    def _bid_values(self, suit: int, kind: int, pos: int, s1, s2) -> tuple[float, float]:
        order = E.suit_order(suit, s1, s2)
        hand = torch.zeros(1, 32, dtype=torch.bool)
        for s, r in self.dealt:
            hand[0, order.index(s) * 8 + r] = True
        with torch.inference_mode():
            q = self.brain.bid(self._bid_input(hand, order, kind, pos, s1, s2,
                                               self.rules_variant == "amsterdam"))[0]
        return float(q[0]), float(q[1])

    def choose_trump(self, suit: str, forced: bool) -> bool:
        if forced:
            return True
        s, n = SUITS.index(suit), len(self.bids)
        kind = E.ROUND1 if n < 4 else E.ROUND2
        s1 = s if kind == E.ROUND1 else self.bids[0][1]
        passed, declared = self._bid_values(s, kind, n % 4, s1, None if kind == E.ROUND1 else s)
        return declared > passed + self.bid_margin

    def choose_forced_suit(self) -> str:
        s1, s2 = self._offered()
        return SUITS[max(range(4), key=lambda t: self._bid_values(t, E.FORCED, 0, s1, s2)[1])]

    # ── card play ────────────────────────────────────────────────────────────
    def _begin_play(self) -> None:
        if self.public is not None:
            return
        declarer, trump, _, forced = self.bids[-1]
        self.kind = E.FORCED if forced else (E.ROUND1 if len(self.bids) <= 4 else E.ROUND2)
        self.s1, self.s2 = self._offered()
        self.order = E.suit_order(trump, self.s1, self.s2)
        self.first, self.declarer = self.bids[0][0], declarer
        self.my_cards = [self.order.index(s) * 8 + r for s, r in self.dealt]
        hands = torch.zeros(1, 4, 32, dtype=torch.bool)
        hands[0, self.seat_idx, self.my_cards] = True
        self.public = self._new_state(hands)

    def _new_state(self, hands) -> E.State:
        K = hands.shape[0]
        full = lambda v: torch.full((K,), v)
        place = lambda s: 4 if s is None else self.order.index(s)
        return E.State(hands, full(self.first), full(self.declarer), full(self.kind),
                       full(place(self.s1)), full(place(self.s2)),
                       full(self.rules_variant == "amsterdam"))

    def _id(self, card) -> int:
        return self.order.index(SUITS.index(card.suit)) * 8 + RANKS.index(card.rank)

    def choose_card(self, trick, trump):
        self._begin_play()
        legal = self.legal_moves(trick, trump)
        if len(legal) == 1:
            card = legal[0]
        else:
            think = lambda: self._think([self._id(c) for c in legal])
            best = main._thread_offload(think) if main._thread_offload else think()
            card = next(c for c in legal if self._id(c) == best)
        self.hand.remove(card)
        return card

    def _think(self, legal: list[int]) -> int:
        with torch.inference_mode():
            start = time.monotonic()
            x, _, _ = self.public.features()
            prior = self.brain.play(x)[0][legal].double()
            if self.worlds <= 0:
                return legal[int(prior.argmax())]
            deals = self._believable_deals()
            if deals is None:
                return legal[int(prior.argmax())]
            states, weight = deals
            value = self._play_out(states, weight, legal, start)
            self.last_values = (prior, value)
            return legal[int((self.PRIOR * prior + (1 - self.PRIOR) * value).argmax())]

    def _propose(self) -> tuple[np.ndarray, np.ndarray]:
        """Random owners of the unseen cards; returns ([K,4,32] hands held now, log weights)."""
        me = self.seat_idx
        poss = self.public.poss[0].numpy()
        mine = self.public.hands[0, me].numpy()
        seen = np.zeros(32, bool)
        count = np.zeros(4, int)
        for seat, c in self.plays:
            seen[c] = True
            count[seat] += 1
        room0 = 8 - count
        room0[me] = 0
        unseen = [c for c in range(32) if not seen[c] and not mine[c]]
        can = {c: np.array([s != me and poss[s, c] for s in range(4)]) for c in unseen}
        unseen.sort(key=lambda c: int(can[c].sum()))
        K = self.PROPOSALS
        hands = np.zeros((K, 4, 32), bool)
        hands[:, me] = mine
        room = np.repeat(room0[None], K, 0)
        logw = np.zeros(K)
        ar = np.arange(K)
        for i, c in enumerate(unseen):
            # A seat that needs every remaining card it can hold must get this one.
            rest = np.sum([can[d] for d in unseen[i:]], 0)
            open_ = can[c] & (room > 0)
            must = open_ & (room >= rest)
            any_must = must.any(1, keepdims=True)
            p = np.where(any_must, must, open_) * room.astype(float)
            total = p.sum(1)
            dead = total <= 0
            logw[dead] = -np.inf
            p[dead, (me + 1) % 4] = 1.0
            p /= p.sum(1, keepdims=True)
            pick = np.minimum((np.cumsum(p, 1) < self.np_rng.random((K, 1))).sum(1), 3)
            logw -= np.log(np.maximum(p[ar, pick], 1e-12))
            hands[ar, pick, c] = True
            room[ar, pick] -= 1
        logw[(room != 0).any(1)] = -np.inf
        return hands, logw

    def _resample(self, logw: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Indices of at most n distinct deals and their weights (systematic resampling;
        exact when there are no more than n deals)."""
        w = np.exp(logw - logw.max())
        w /= w.sum()
        if len(w) <= n:
            keep = np.nonzero(w > 1e-6)[0]
            return keep, w[keep] / w[keep].sum()
        at = (np.arange(n) + self.np_rng.random()) / n
        idx = np.minimum(np.searchsorted(np.cumsum(w), at), len(w) - 1)
        keep, times = np.unique(idx, return_counts=True)
        return keep, times / n

    def _believable_deals(self) -> tuple[E.State, np.ndarray] | None:
        """Likely deals and their weights; None if no proposal obeys every inference."""
        hands, logw = self._propose()
        if not np.isfinite(logw).any():
            return None
        for seat, c in self.plays:
            hands[:, seat, c] = True          # back to the original deal
        _, first = np.unique(np.packbits(hands.reshape(len(hands), -1), axis=1),
                             axis=0, return_index=True)
        if len(first) < len(hands):
            # Few deals are left: each once, all equally likely by the rules.
            first = first[np.isfinite(logw[first])]
            hands, logw = hands[first], np.zeros(len(first))
        else:
            ok = np.isfinite(logw)
            hands, logw = hands[ok], logw[ok]
        logw = logw + self._bid_evidence(torch.from_numpy(hands))
        idx, w = self._resample(logw, self.CANDIDATES)
        deals = torch.from_numpy(hands[idx])
        states, evidence = self._play_evidence(deals)
        idx, w = self._resample(np.log(w) + evidence, self.worlds)
        mix = self.np_rng.permutation(len(idx))
        return states.select(torch.from_numpy(idx[mix])), w[mix]

    def _bid_evidence(self, hands) -> np.ndarray:
        """Log-likelihood of the other seats' bids; hands [K,4,32] in play order."""
        total = torch.zeros(hands.shape[0])
        by_suit = hands.view(-1, 4, 4, 8)
        s1, s2 = self._offered()
        for n, (seat, suit, declared, forced) in enumerate(self.bids):
            if seat == self.seat_idx:
                continue
            kind = E.FORCED if forced else (E.ROUND1 if n < 4 else E.ROUND2)
            second = None if kind == E.ROUND1 else s2

            def values(t):
                order = E.suit_order(t, s1, second)
                h = by_suit[:, seat][:, [self.order.index(s) for s in order]].reshape(-1, 32)
                return self.brain.bid(self._bid_input(
                    h, order, kind, 0 if forced else n % 4, s1, second,
                    self.rules_variant == "amsterdam"))
            if forced:
                q = torch.stack([values(t)[:, 1] for t in range(4)], 1)
                act = suit
            else:
                q, act = values(suit), int(declared)
            p = torch.softmax(q / self.BID_TEMP, 1)[:, act]
            total += torch.log((1 - self.SLIP) * p + self.SLIP / q.shape[1])
        return total.double().numpy()

    def _play_evidence(self, deals) -> tuple[E.State, np.ndarray]:
        """Replay the round in every deal; log-likelihood of the others' cards."""
        st = self._new_state(deals)
        K = deals.shape[0]
        xs, legals, cards = [], [], []
        for seat, c in self.plays:
            if seat != self.seat_idx:
                x, _, legal = st.features()
                xs.append(x)
                legals.append(legal)
                cards.append(c)
            st.step(torch.full((K,), c))
        if not xs:
            return st, np.zeros(K)
        legal = torch.cat(legals)
        choice = (legal.sum(1) > 1).nonzero()[:, 0]
        card = torch.tensor(cards).repeat_interleave(K)
        logp = torch.zeros(len(xs) * K)
        if len(choice):
            lg = legal[choice]
            q = self.brain.play(torch.cat(xs)[choice]).masked_fill(~lg, -1e9)
            p = torch.softmax(q / self.PLAY_TEMP, 1).gather(1, card[choice, None])[:, 0]
            logp[choice] = torch.log((1 - self.SLIP) * p + self.SLIP / lg.sum(1))
        return st, logp.view(-1, K).sum(0).double().numpy()

    def _play_out(self, states: E.State, weight, legal: list[int], start: float):
        """Weighted average result (own team, network units) of each legal card."""
        A, K = len(legal), len(weight)
        sign = 1.0 if self.team == 0 else -1.0
        total, mass = torch.zeros(A, dtype=torch.double), 0.0
        w = torch.from_numpy(weight)
        for lo in range(0, K, self.CHUNK):
            t0 = time.monotonic()
            idx = torch.arange(lo, min(K, lo + self.CHUNK))
            st = states.select(idx.repeat_interleave(A))
            st.step(torch.tensor(legal).repeat(len(idx)))
            while st.n < 32:
                x, _, lg = st.features()
                many = (lg.sum(1) > 1).nonzero()[:, 0]
                card = lg.int().argmax(1)
                if len(many):
                    q = self.brain.play(x[many]).masked_fill(~lg[many], -1e9)
                    card[many] = q.argmax(1)
                st.step(card)
            r = st.result().view(len(idx), A).double() * sign / E.SCALE
            total += (r * w[idx, None]).sum(0)
            mass += float(w[idx].sum())
            now = time.monotonic()
            if now - start + (now - t0) > self.budget:
                break
        return total / mass
